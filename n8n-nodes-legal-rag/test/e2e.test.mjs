// End to end: the compiled Legal RAG and Legal RAG Trigger nodes against the real FastAPI app.
//
// Starts the API (uvicorn) on a throwaway Postgres database (legal_rag_e2e, dropped and re-created),
// with a fake OpenAI-compatible server for embeddings and chat so results are deterministic and free,
// and a local HTTP server standing in for n8n's webhook endpoint. Needs Python with requirements.txt
// installed and Postgres with pgvector (docker compose up -d db). Skips when either is missing,
// unless LEGAL_RAG_E2E=required (CI), where it fails instead.
//
// Settings: PYTHON (default: ../.venv, then python3), DATABASE_URL (server to create the test db on).

import assert from 'node:assert/strict';
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { after, before, describe, test } from 'node:test';
import { fileURLToPath } from 'node:url';

const require = createRequire(import.meta.url);
const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..', '..');
const ANNEX = join(ROOT, 'samples', 'aneks_ugovora_ana_jovic.txt');
const API_KEY = 'e2e-api-key';
const DIM = 8;

const python =
	process.env.PYTHON ??
	[join(ROOT, '.venv', 'Scripts', 'python.exe'), join(ROOT, '.venv', 'bin', 'python')].find(existsSync) ??
	'python3';

// Create the test database; its connection string, or why it could not be made.
function createDatabase() {
	const script = `import sys, psycopg
from psycopg import conninfo
with psycopg.connect(sys.argv[1], autocommit=True, connect_timeout=3) as c:
    c.execute("DROP DATABASE IF EXISTS legal_rag_e2e WITH (FORCE)")
    c.execute("CREATE DATABASE legal_rag_e2e")
print(conninfo.make_conninfo(sys.argv[1], dbname="legal_rag_e2e"))`;
	const url = process.env.DATABASE_URL ?? 'postgresql://rag:rag@localhost:5432/rag';
	const run = spawnSync(python, ['-c', script, url], { encoding: 'utf8' });
	if (run.status === 0) return { url: run.stdout.trim() };
	return { skip: `no Python with psycopg or no Postgres (${(run.error?.message ?? run.stderr).trim().split('\n').pop()})` };
}

const database = createDatabase();
const skip = database.skip && process.env.LEGAL_RAG_E2E !== 'required' ? database.skip : false;

// --- Servers ----------------------------------------------------------------------------------

function listen(handler) {
	const server = createServer(handler);
	return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

const urlOf = (server, path = '') => `http://127.0.0.1:${server.address().port}${path}`;

async function readBody(req) {
	const chunks = [];
	for await (const chunk of req) chunks.push(chunk);
	return Buffer.concat(chunks);
}

/** The LLM's part of an audit, done with regular expressions on the sample templates. */
function fakeExtraction(text) {
	const match = (re) => re.exec(text)?.[1] ?? null;
	const date = (re) => {
		const m = re.exec(text);
		return m ? `${m[3]}-${m[2].padStart(2, '0')}-${m[1].padStart(2, '0')}` : null;
	};
	const leave = match(/godišnji odmor u trajanju od (\d+)/);
	return {
		document_type: /^\s*ANEKS/.test(text) ? 'annex' : 'contract',
		employer_name: match(/Poslodavca:\s*([^,\n]+)/),
		employer_pib: match(/PIB\s*(\d+)/),
		employee_name: match(/Zaposlen\w*:\s*(.+?)\s+iz\b/),
		annual_leave_days: leave && Number(leave),
		signing_date: date(/Zaključen dana (\d{1,2})\.(\d{1,2})\.(\d{4})/),
		start_date: date(/(?:počinje sa radom|Počev od) (\d{1,2})\.(\d{1,2})\.(\d{4})/),
		amends_contract_date: date(/menja se Ugovor o radu zaključen\D*?dana (\d{1,2})\.(\d{1,2})\.(\d{4})/),
	};
}

/** OpenAI-compatible /embeddings and /chat/completions with fixed, content-derived answers. */
async function fakeLlm(req, res) {
	const body = JSON.parse((await readBody(req)).toString());
	let reply;
	if (req.url.endsWith('/embeddings')) {
		const vector = (t) => [...createHash('sha256').update(t).digest().subarray(0, DIM)].map((b) => b / 255 + 0.01);
		reply = {
			object: 'list',
			model: body.model,
			data: [].concat(body.input).map((t, index) => ({ object: 'embedding', index, embedding: vector(t) })),
			usage: { prompt_tokens: 1, total_tokens: 1 },
		};
	} else {
		const user = body.messages.at(-1).content;
		const content = body.response_format
			? JSON.stringify(fakeExtraction(user))
			: /PDV/.test(user)
				? 'Nisam pronašao odgovor u dokumentima.'
				: 'Zaposlena ima pravo na 18 radnih dana godišnjeg odmora [1].';
		reply = {
			id: 'fake',
			object: 'chat.completion',
			created: 0,
			model: body.model,
			choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
			usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
		};
	}
	res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(reply));
}

/** Stands in for n8n's webhook endpoint: keeps every delivery's raw body and headers. */
function receiver() {
	const waiting = [];
	const queued = [];
	const handler = async (req, res) => {
		const delivery = { headers: req.headers, raw: await readBody(req) };
		res.writeHead(200).end();
		const next = waiting.shift();
		if (next) next(delivery);
		else queued.push(delivery);
	};
	const next = () =>
		queued.length
			? Promise.resolve(queued.shift())
			: new Promise((resolve, reject) => {
					waiting.push(resolve);
					AbortSignal.timeout(10_000).addEventListener('abort', () => reject(new Error('no delivery in 10 s')));
				});
	return { handler, next };
}

async function startApi(databaseUrl, llmUrl) {
	const probe = await listen(() => {});
	const port = probe.address().port;
	await new Promise((resolve) => probe.close(resolve));
	const env = {
		...process.env,
		DATABASE_URL: databaseUrl,
		// The fake n8n listens on loopback, which the webhook guard refuses unless listed.
		WEBHOOK_ALLOWED_HOSTS: '127.0.0.1',
		OPENAI_BASE_URL: llmUrl,
		OPENAI_API_KEY: 'fake',
		AZURE_OPENAI_ENDPOINT: '',
		EMBEDDING_MODEL: 'fake-embedding',
		EMBEDDING_DIM: String(DIM),
		CHAT_MODEL: 'fake-chat',
		EMBEDDING_REQUESTS_PER_MINUTE: '0',
		CHAT_REQUESTS_PER_MINUTE: '0',
		API_KEY,
	};
	const api = spawn(python, ['-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', String(port)], {
		cwd: ROOT,
		env,
	});
	let log = '';
	api.stdout.on('data', (d) => (log += d));
	api.stderr.on('data', (d) => (log += d));
	const url = `http://127.0.0.1:${port}`;
	for (let i = 0; i < 100; i++) {
		if (api.exitCode !== null) break;
		try {
			if ((await fetch(`${url}/health`)).ok) return { api, url, log: () => log };
		} catch {
			// not listening yet
		}
		await new Promise((r) => setTimeout(r, 200));
	}
	api.kill();
	throw new Error(`The API did not start:\n${log}`);
}

// --- Fake n8n contexts --------------------------------------------------------------------------

/** n8n's httpRequestWithAuthentication, as far as the nodes use it, with the credential's key. */
function requester(apiKey) {
	return async (_credential, options) => {
		const url = new URL(options.url);
		for (const [key, value] of Object.entries(options.qs ?? {})) {
			for (const v of [].concat(value)) url.searchParams.append(key, String(v));
		}
		const headers = { 'X-API-Key': apiKey };
		let body = options.body;
		if (body !== undefined && !(body instanceof FormData)) {
			body = JSON.stringify(body);
			headers['Content-Type'] = 'application/json';
		}
		const response = await fetch(url, { method: options.method, headers, body });
		const text = await response.text();
		const parsed = text && options.json !== false ? JSON.parse(text) : text;
		if (!response.ok && !options.ignoreHttpStatusErrors) {
			throw Object.assign(new Error(`HTTP ${response.status}: ${text}`), { httpCode: String(response.status) });
		}
		return options.returnFullResponse ? { statusCode: response.status, body: parsed } : parsed;
	};
}

const node = { name: 'Legal RAG', type: 'n8n-nodes-legal-rag.legalRag', typeVersion: 1, parameters: {} };

function contexts(apiUrl) {
	const credentials = { baseUrl: apiUrl, apiKey: API_KEY };
	const helpers = { httpRequestWithAuthentication: requester(API_KEY) };
	return {
		execute: (params, binary) => ({
			getInputData: () => [{ json: {} }],
			getNodeParameter: (name, _i, fallback) => (name in params ? params[name] : fallback),
			getCredentials: async () => credentials,
			getNode: () => node,
			continueOnFail: () => false,
			helpers: {
				...helpers,
				assertBinaryData: () => binary,
				getBinaryDataBuffer: async () => binary.buffer,
			},
		}),
		hook: (staticData, events, webhookUrl) => ({
			getNodeWebhookUrl: () => webhookUrl,
			getWorkflowStaticData: () => staticData,
			getNodeParameter: (name) => ({ events })[name],
			getCredentials: async () => credentials,
			getNode: () => ({ ...node, name: 'Legal RAG Trigger', type: 'n8n-nodes-legal-rag.legalRagTrigger' }),
			helpers,
		}),
		webhook: (staticData, delivery) => {
			const response = { status: 200 };
			const res = {
				status(code) {
					response.status = code;
					return res;
				},
				json(body) {
					response.body = body;
					return res;
				},
			};
			return {
				response,
				ctx: {
					getRequestObject: () => ({ rawBody: delivery.raw }),
					getHeaderData: () => delivery.headers,
					getBodyData: () => JSON.parse(delivery.raw.toString()),
					getWorkflowStaticData: () => staticData,
					getResponseObject: () => res,
					helpers: { returnJsonArray: (data) => [].concat(data).map((json) => ({ json })) },
				},
			};
		},
	};
}

// --- Tests ---------------------------------------------------------------------------------------

describe('Legal RAG nodes against the live API', { skip, timeout: 120_000 }, () => {
	const n8n = receiver();
	const staticData = {};
	let legalRag, trigger, hooks, llm, hookServer, api, ctx, webhookUrl, documentId;

	const run = async (params, binary) => (await legalRag.execute.call(ctx.execute(params, binary)))[0].map((i) => i.json);

	/** The next delivery, passed through the trigger's webhook() like n8n would. */
	async function triggered(event) {
		const delivery = await n8n.next();
		assert.equal(delivery.headers['x-legal-rag-event'], event);
		const { ctx: webhookCtx, response } = ctx.webhook(staticData, delivery);
		const result = await trigger.webhook.call(webhookCtx);
		assert.equal(response.status, 200, JSON.stringify(response.body));
		const [[item]] = result.workflowData;
		assert.equal(item.json.id, delivery.headers['x-legal-rag-delivery']);
		return { item: item.json, delivery };
	}

	before(async () => {
		if (database.skip) throw new Error(database.skip);
		// The compiled nodes, as n8n loads them: run `npm run build` first.
		legalRag = new (require('../dist/nodes/LegalRag/LegalRag.node.js').LegalRag)();
		trigger = new (require('../dist/nodes/LegalRag/LegalRagTrigger.node.js').LegalRagTrigger)();
		hooks = trigger.webhookMethods.default;
		llm = await listen(fakeLlm);
		hookServer = await listen(n8n.handler);
		webhookUrl = urlOf(hookServer, '/webhook/e2e-workflow/webhook');
		api = await startApi(database.url, urlOf(llm, '/v1'));
		ctx = contexts(api.url);
	});

	after(() => {
		api?.api.kill();
		llm?.close();
		hookServer?.close();
	});

	test('activating the trigger registers its webhook URL, events and a secret', async () => {
		const hook = ctx.hook(staticData, ['document.indexed', 'answer.flagged'], webhookUrl);
		assert.equal(await hooks.checkExists.call(hook), false);
		assert.equal(await hooks.create.call(hook), true);
		assert.equal(typeof staticData.webhookId, 'number');
		assert.match(staticData.webhookSecret, /^[0-9a-f]{64}$/);
		assert.equal(await hooks.checkExists.call(hook), true);

		const listed = await (await fetch(`${api.url}/webhooks`, { headers: { 'X-API-Key': API_KEY } })).json();
		const mine = listed.find((h) => h.id === staticData.webhookId);
		assert.deepEqual(mine.events, ['document.indexed', 'answer.flagged']);
		assert.equal(mine.secret, `****${staticData.webhookSecret.slice(-4)}`);
		assert.equal((await fetch(`${api.url}/webhooks`)).status, 401, 'the API key is enforced');
	});

	test('Upload → signed document.indexed → the trigger verifies it and starts the workflow', async () => {
		const buffer = readFileSync(ANNEX);
		const [uploaded] = await run(
			{ resource: 'document', operation: 'upload', binaryPropertyName: 'data', options: {} },
			{ fileName: 'aneks_ugovora_ana_jovic.txt', mimeType: 'text/plain', buffer },
		);
		assert.equal(uploaded.duplicate, false);
		assert.equal(uploaded.language_script, 'latin');
		documentId = uploaded.document_id;

		const { item, delivery } = await triggered('document.indexed');
		assert.equal(item.event, 'document.indexed');
		assert.deepEqual(item.data, {
			document_id: documentId,
			filename: 'aneks_ugovora_ana_jovic.txt',
			chunk_count: uploaded.chunks,
			language_script: 'latin',
			pages_without_text: [],
		});

		// A body changed in transit, or a delivery signed with another secret, is rejected with 401.
		const tampered = { ...delivery, raw: Buffer.from(delivery.raw.toString().replace('latin', 'cyrillic')) };
		const forged = ctx.webhook(staticData, tampered);
		assert.deepEqual(await trigger.webhook.call(forged.ctx), { noWebhookResponse: true });
		assert.equal(forged.response.status, 401);
		const otherSecret = ctx.webhook({ webhookSecret: 'f'.repeat(64) }, delivery);
		await trigger.webhook.call(otherSecret.ctx);
		assert.equal(otherSecret.response.status, 401);
	});

	test('Ask with no answer in the documents → answered: false and a signed answer.flagged', async () => {
		const question = 'Kolika je stopa PDV-a u Srbiji?';
		const [answer] = await run({
			resource: 'question',
			operation: 'ask',
			question,
			documents: [documentId],
			simplify: true,
			options: {},
		});
		assert.equal(answer.answered, false);
		const { item } = await triggered('answer.flagged');
		assert.equal(item.data.question, question);
		assert.deepEqual(item.data.documents, [documentId]);
		assert.ok(item.data.sources.length > 0 && item.data.sources[0].text.includes('ANEKS'));
	});

	test('Audit Contract catches the annex’s 18 days of annual leave', async () => {
		const [audit] = await run({ resource: 'document', operation: 'audit', documentId });
		assert.equal(audit.has_violations, true);
		assert.equal(audit.violations_count, 1);
		assert.equal(audit.truncated, false);
		const [violation] = audit.violations;
		assert.equal(violation.code, 'conflicts_with_law');
		assert.equal(violation.field, 'annual_leave_days');
		assert.equal(violation.actual_value, 18);
		assert.equal(violation.legal_limit, 'at least 20 working days');
		assert.equal(violation.law_reference, 'Zakon o radu, čl. 69');
		assert.equal(audit.extracted.document_type, 'annex');
	});

	test('a registration whose secret was lost is replaced, and deactivating removes it', async () => {
		const lost = {};
		const hook = ctx.hook(lost, ['document.indexed', 'answer.flagged'], webhookUrl);
		assert.equal(await hooks.checkExists.call(hook), false, 'the old registration is deleted');
		assert.equal(await hooks.create.call(hook), true);
		assert.notEqual(lost.webhookId, staticData.webhookId);

		assert.equal(await hooks.delete.call(hook), true);
		assert.deepEqual(lost, {});
		assert.equal(await hooks.delete.call(ctx.hook(staticData, [], webhookUrl)), true, 'already gone counts as deleted');
		const listed = await (await fetch(`${api.url}/webhooks`, { headers: { 'X-API-Key': API_KEY } })).json();
		assert.deepEqual(listed, []);

		const [deleted] = await run({ resource: 'document', operation: 'delete', documentId });
		assert.deepEqual(deleted, { deleted: true, documentId });
	});
});
