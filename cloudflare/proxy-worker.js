// SPDX-License-Identifier: GPL-3.0-or-later
// Endpoint Cloudflare Worker Proxy — Industry-grade
//
// Routes API requests from api.endpoint.dpdns.org to per-user cloudflared tunnels.
//
// Required bindings (configure in Cloudflare Dashboard):
//   KV namespace: TUNNEL_MAP
//     key: user:<sha256(api_key)>
//     value: {"tunnel_url":"https://...","registered_at":1712345678}
//
// Endpoints:
//   POST /__register    - Register/update tunnel URL (Bearer <engine-api-key>)
//   POST /__unregister  - Remove tunnel mapping
//   GET  /__health      - Worker health check
//   OPTIONS /*          - CORS preflight
//   /*                  - Proxy to user's tunnel

const KV_KEY_PREFIX = "user:";
const UPSTREAM_TIMEOUT_MS = 30000;
const RATE_LIMIT_WINDOW_MS = 60000;
const RATE_LIMIT_MAX = 100; // requests per IP per minute

// In-memory rate store — resets on cold start. For production,
// consider using Durable Objects or KV for persistent rate tracking.
const rateStore = new Map();

function sha256Hex(data) {
	const encoder = new TextEncoder();
	return crypto.subtle.digest("SHA-256", encoder.encode(data)).then((buf) => {
		return [...new Uint8Array(buf)]
			.map((b) => b.toString(16).padStart(2, "0"))
			.join("");
	});
}

async function hashKey(apiKey) {
	const hex = await sha256Hex(apiKey);
	return KV_KEY_PREFIX + hex;
}

function corsHeaders() {
	return {
		"Access-Control-Allow-Origin": "*",
		"Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, PATCH, OPTIONS",
		"Access-Control-Allow-Headers": "Content-Type, Authorization, X-Request-ID",
		"Access-Control-Expose-Headers":
			"X-Request-ID, X-Proxy-Version, Retry-After",
		"Access-Control-Max-Age": "86400",
	};
}

function openaiError(status, message, code = null, requestId = null) {
	const headers = {
		"Content-Type": "application/json",
		...corsHeaders(),
	};
	if (requestId) headers["X-Request-ID"] = requestId;
	return new Response(
		JSON.stringify({
			error: {
				message: message,
				type: status >= 500 ? "server_error" : "invalid_request_error",
				param: null,
				code: code,
			},
		}),
		{ status, headers },
	);
}

function jsonResponse(data, status = 200, extraHeaders = {}) {
	return new Response(JSON.stringify(data), {
		status,
		headers: {
			"Content-Type": "application/json",
			...corsHeaders(),
			...extraHeaders,
		},
	});
}

function extractApiKey(request) {
	const auth = request.headers.get("Authorization") || "";
	if (auth.startsWith("Bearer ")) {
		const key = auth.slice(7).trim();
		return key || null;
	}
	return null;
}

function checkRateLimit(clientIp) {
	const now = Date.now();
	const windowStart = now - RATE_LIMIT_WINDOW_MS;

	let hits = rateStore.get(clientIp) || [];
	hits = hits.filter((t) => t > windowStart);

	if (hits.length >= RATE_LIMIT_MAX) {
		return false;
	}

	hits.push(now);
	rateStore.set(clientIp, hits);

	// Evict stale entries periodically (at 2x the limit to avoid per-request scans)
	if (rateStore.size > RATE_LIMIT_MAX * 2) {
		for (const [ip, times] of rateStore) {
			const valid = times.filter((t) => t > windowStart);
			if (valid.length === 0) {
				rateStore.delete(ip);
			} else {
				rateStore.set(ip, valid);
			}
		}
	}

	return true;
}

function requireKvBinding(env) {
	if (!env?.TUNNEL_MAP) {
		return openaiError(
			500,
			"Worker misconfigured: TUNNEL_MAP KV namespace not bound",
			"misconfigured",
		);
	}
	return null;
}

async function withTimeout(promise, ms, label = "request") {
	let timer;
	const timeout = new Promise((_, reject) => {
		timer = setTimeout(
			() => reject(new Error(`${label} timed out after ${ms}ms`)),
			ms,
		);
	});
	try {
		return await Promise.race([promise, timeout]);
	} finally {
		clearTimeout(timer);
	}
}

async function handleRegister(request, env) {
	if (request.method !== "POST") {
		return jsonResponse({ error: "Method not allowed" }, 405);
	}

	const err = requireKvBinding(env);
	if (err) return err;

	const apiKey = extractApiKey(request);
	if (!apiKey) {
		return openaiError(
			401,
			"Missing or empty Authorization header",
			"invalid_api_key",
		);
	}
	if (apiKey.length < 8) {
		return openaiError(401, "API key too short", "invalid_api_key");
	}

	let body;
	try {
		body = await withTimeout(request.json(), 5000, "reading request body");
	} catch (e) {
		if (e instanceof TypeError && e.message.includes("JSON")) {
			return openaiError(400, "Invalid JSON body", "invalid_request");
		}
		return openaiError(400, "Failed to read request body", "invalid_request");
	}

	const tunnelUrl = body?.tunnel_url;
	if (!tunnelUrl || typeof tunnelUrl !== "string") {
		return openaiError(
			400,
			"Missing or invalid 'tunnel_url' in request body",
			"invalid_request",
		);
	}

	const cleanUrl = tunnelUrl.replace(/\/+$/, "");
	if (!cleanUrl.startsWith("https://")) {
		return openaiError(
			400,
			"tunnel_url must start with https://",
			"invalid_request",
		);
	}

	try {
		new URL(cleanUrl);
	} catch {
		return openaiError(400, "tunnel_url is not a valid URL", "invalid_request");
	}

	const key = await hashKey(apiKey);
	await withTimeout(
		env.TUNNEL_MAP.put(
			key,
			JSON.stringify({ tunnel_url: cleanUrl, registered_at: Date.now() }),
			{ expirationTtl: 7200 },
		),
		5000,
		"KV write",
	);

	return jsonResponse({ status: "ok", tunnel_url: cleanUrl });
}

async function handleUnregister(request, env) {
	if (request.method !== "POST") {
		return jsonResponse({ error: "Method not allowed" }, 405);
	}

	const err = requireKvBinding(env);
	if (err) return err;

	const apiKey = extractApiKey(request);
	if (!apiKey) {
		return openaiError(401, "Missing Authorization header", "invalid_api_key");
	}

	const key = await hashKey(apiKey);
	try {
		await withTimeout(env.TUNNEL_MAP.delete(key), 5000, "KV delete");
	} catch (e) {
		return openaiError(502, `Failed to unregister: ${e.message}`, "kv_error");
	}

	return jsonResponse({ status: "ok" });
}

async function handleProxy(request, env) {
	const err = requireKvBinding(env);
	if (err) return err;

	const apiKey = extractApiKey(request);
	if (!apiKey) {
		return openaiError(
			401,
			"Missing Authorization header — include: Authorization: Bearer <your-api-key>",
			"invalid_api_key",
		);
	}

	const key = await hashKey(apiKey);
	let record;
	try {
		record = await withTimeout(env.TUNNEL_MAP.get(key), 3000, "KV read");
	} catch (e) {
		return openaiError(
			502,
			`Failed to look up tunnel: ${e.message}`,
			"kv_error",
		);
	}

	if (!record) {
		return openaiError(
			404,
			"No tunnel registered for this API key. Boot your VPS with: endpoint boot",
			"tunnel_not_found",
		);
	}

	let tunnelUrl;
	try {
		tunnelUrl = JSON.parse(record).tunnel_url;
	} catch {
		return openaiError(
			500,
			"Invalid tunnel record in KV store",
			"internal_error",
		);
	}

	const url = new URL(request.url);
	const targetUrl = tunnelUrl.replace(/\/+$/, "") + url.pathname + url.search;

	// Build forwarded headers
	const headers = new Headers(request.headers);
	headers.set("Host", new URL(tunnelUrl).host);
	headers.set("X-Forwarded-Host", url.host);
	headers.set("X-Forwarded-Proto", url.protocol.replace(":", ""));
	headers.set(
		"X-Forwarded-For",
		request.headers.get("CF-Connecting-IP") ||
			request.headers.get("X-Forwarded-For") ||
			"unknown",
	);
	headers.delete("CF-Connecting-IP");
	headers.delete("CF-Worker");
	headers.delete("CF-Ray");

	// Buffer body for POST/PUT/PATCH so it can be replayed on retry.
	// A ReadableStream can only be consumed once; an ArrayBuffer is reusable.
	let body = null;
	if (!["GET", "HEAD"].includes(request.method)) {
		body = await request.clone().arrayBuffer();
	}

	// Attempt upstream call with 1 retry on transient failures
	let lastError = null;
	for (let attempt = 0; attempt < 2; attempt++) {
		try {
			const response = await withTimeout(
				fetch(targetUrl, {
					method: request.method,
					headers: headers,
					body: body,
					redirect: "manual",
				}),
				UPSTREAM_TIMEOUT_MS,
				`upstream (attempt ${attempt + 1})`,
			);

			// Build response headers
			const responseHeaders = new Headers(response.headers);
			for (const [key, value] of Object.entries(corsHeaders())) {
				responseHeaders.set(key, value);
			}

			return new Response(response.body, {
				status: response.status,
				statusText: response.statusText,
				headers: responseHeaders,
			});
		} catch (err) {
			lastError = err;
			// Only retry on network errors, not on bad responses
			if (
				err.message &&
				(err.message.includes("timed out") ||
					err.message.includes("reset") ||
					err.message.includes("refused"))
			) {
				continue;
			}
			break;
		}
	}

	return openaiError(
		502,
		"Upstream tunnel unreachable",
		"upstream_error",
	);
}

async function handleHealth(env) {
	const kvOk = env?.TUNNEL_MAP != null;
	let tunnelCount = -1;
	if (kvOk) {
		try {
			const result = await env.TUNNEL_MAP.list({
				prefix: KV_KEY_PREFIX,
				limit: 1000,
			});
			tunnelCount = result.keys.length;
		} catch {
			tunnelCount = -1;
		}
	}
	return jsonResponse({
		status: "ok",
		proxy: "endpoint",
		version: "0.1.1",
		kv_bound: kvOk,
		registered_tunnels: tunnelCount,
		rate_limit: {
			window_ms: RATE_LIMIT_WINDOW_MS,
			max_per_window: RATE_LIMIT_MAX,
		},
	});
}

export default {
	async fetch(request, env, _ctx) {
		const url = new URL(request.url);
		const clientIp = request.headers.get("CF-Connecting-IP") || "unknown";

		// Rate limit by IP (except health checks)
		if (url.pathname !== "/__health") {
			if (!checkRateLimit(clientIp)) {
				return jsonResponse(
					{
						error: {
							message: "Rate limit exceeded. Try again later.",
							type: "rate_limit_error",
							param: null,
							code: "rate_limit_exceeded",
						},
					},
					429,
					{ "Retry-After": "60" },
				);
			}
		}

		// CORS preflight
		if (request.method === "OPTIONS") {
			return new Response(null, { status: 204, headers: corsHeaders() });
		}

		try {
			if (url.pathname === "/__register") {
				return await handleRegister(request, env);
			}

			if (url.pathname === "/__unregister") {
				return await handleUnregister(request, env);
			}

			if (url.pathname === "/__health") {
				return await handleHealth(env);
			}

			return await handleProxy(request, env);
		} catch (err) {
			return openaiError(
				500,
				`Internal proxy error: ${err?.message || "unknown"}`,
				"internal_error",
			);
		}
	},
};
