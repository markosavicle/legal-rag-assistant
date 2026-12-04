import { createHmac, timingSafeEqual } from 'crypto';

/** The X-Legal-RAG-Signature value the API sends: sha256=<hex HMAC-SHA256 of the raw body>. */
export function sign(secret: string, body: Buffer | string): string {
	return `sha256=${createHmac('sha256', secret).update(body).digest('hex')}`;
}

/** Constant-time check of a delivery's signature header against its raw body. */
export function verifySignature(secret: string, body: Buffer | string, header: unknown): boolean {
	if (typeof header !== 'string') return false;
	const expected = Buffer.from(sign(secret, body));
	const actual = Buffer.from(header);
	return actual.length === expected.length && timingSafeEqual(actual, expected);
}
