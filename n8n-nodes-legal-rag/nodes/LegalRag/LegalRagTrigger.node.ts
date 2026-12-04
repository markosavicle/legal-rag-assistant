import type {
	IDataObject,
	IHookFunctions,
	INodeType,
	INodeTypeDescription,
	IWebhookFunctions,
	IWebhookResponseData,
	JsonObject,
} from 'n8n-workflow';
import { NodeApiError, NodeConnectionTypes } from 'n8n-workflow';

import { legalRagRequest } from './GenericFunctions';
import { verifySignature } from './signature';

const sameEvents = (a: unknown, b: string[]) =>
	Array.isArray(a) && [...a].sort().join(',') === [...b].sort().join(',');

/** DELETE /webhooks/{id}; a webhook that is already gone counts as deleted. */
async function deleteWebhook(this: IHookFunctions, id: unknown): Promise<void> {
	const response = (await legalRagRequest.call(this, 'DELETE', `/webhooks/${id}`, {
		returnFullResponse: true,
		ignoreHttpStatusErrors: true,
	})) as { statusCode: number; body: unknown };
	if (response.statusCode !== 204 && response.statusCode !== 404) {
		throw new NodeApiError(this.getNode(), (response.body ?? {}) as JsonObject, {
			httpCode: String(response.statusCode),
			message: `Could not delete Legal RAG webhook ${id}`,
		});
	}
}

// Registers this workflow's URL with the API's outbound webhooks while the workflow is active, and
// checks every delivery's HMAC-SHA256 signature with the secret the API returned at registration.
export class LegalRagTrigger implements INodeType {
	description: INodeTypeDescription = {
		displayName: 'Legal RAG Trigger',
		name: 'legalRagTrigger',
		icon: { light: 'file:legalRag.svg', dark: 'file:legalRag.dark.svg' },
		group: ['trigger'],
		version: [1],
		subtitle: '={{$parameter["events"].join(", ")}}',
		description: 'Starts the workflow when Legal RAG Assistant indexes or deletes a document, or cannot answer a question',
		defaults: { name: 'Legal RAG Trigger' },
		inputs: [],
		outputs: [NodeConnectionTypes.Main],
		credentials: [{ name: 'legalRagApi', required: true }],
		webhooks: [{ name: 'default', httpMethod: 'POST', responseMode: 'onReceived', path: 'webhook' }],
		properties: [
			{
				displayName:
					"The Legal RAG API must be able to reach this n8n's webhook URL (set by WEBHOOK_URL). Activating the workflow registers it with the API; deactivating removes it.",
				name: 'notice',
				type: 'notice',
				default: '',
			},
			{
				displayName: 'Events',
				name: 'events',
				type: 'multiOptions',
				required: true,
				default: [],
				options: [
					{
						name: 'Answer Flagged',
						value: 'answer.flagged',
						description: 'A question was asked that the documents do not answer (answered: false)',
					},
					{
						name: 'Document Deleted',
						value: 'document.deleted',
						description: 'A document and its passages were removed',
					},
					{
						name: 'Document Indexed',
						value: 'document.indexed',
						description: 'A document was uploaded and indexed',
					},
				],
			},
		],
	};

	webhookMethods = {
		default: {
			async checkExists(this: IHookFunctions): Promise<boolean> {
				const url = this.getNodeWebhookUrl('default');
				const data = this.getWorkflowStaticData('node');
				const events = this.getNodeParameter('events') as string[];
				const hooks = (await legalRagRequest.call(this, 'GET', '/webhooks')) as IDataObject[];
				for (const hook of hooks.filter((h) => h.url === url)) {
					if (hook.id === data.webhookId && data.webhookSecret && sameEvents(hook.events, events)) return true;
					// Left by an earlier activation whose secret is lost, or for other events: replace it.
					await deleteWebhook.call(this, hook.id);
				}
				return false;
			},

			async create(this: IHookFunctions): Promise<boolean> {
				const hook = (await legalRagRequest.call(this, 'POST', '/webhooks', {
					body: { url: this.getNodeWebhookUrl('default'), events: this.getNodeParameter('events') },
				})) as IDataObject;
				const data = this.getWorkflowStaticData('node');
				data.webhookId = hook.id;
				data.webhookSecret = hook.secret;
				return true;
			},

			async delete(this: IHookFunctions): Promise<boolean> {
				const data = this.getWorkflowStaticData('node');
				if (data.webhookId !== undefined) await deleteWebhook.call(this, data.webhookId);
				delete data.webhookId;
				delete data.webhookSecret;
				return true;
			},
		},
	};

	async webhook(this: IWebhookFunctions): Promise<IWebhookResponseData> {
		const req = this.getRequestObject();
		const secret = this.getWorkflowStaticData('node').webhookSecret as string | undefined;
		if (!req.rawBody && typeof req.readRawBody === 'function') await req.readRawBody();
		if (!secret || !req.rawBody || !verifySignature(secret, req.rawBody, this.getHeaderData()['x-legal-rag-signature'])) {
			this.getResponseObject().status(401).json({ message: 'Invalid or missing X-Legal-RAG-Signature' });
			return { noWebhookResponse: true };
		}
		return { workflowData: [this.helpers.returnJsonArray(this.getBodyData())] };
	}
}
