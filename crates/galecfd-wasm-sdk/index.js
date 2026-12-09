/**
 * @galecfd/webgpu — TypeScript / JavaScript WebGPU & Remote Worker SDK for GaleCFD v1.2
 */

export function buildEmbedUrl(options) {
  const url = new URL(options.baseUrl, typeof window !== "undefined" ? window.location.href : "http://localhost/");
  if (options.profile) {
    url.searchParams.set("profile", options.profile);
  }
  if (options.modules) {
    const val = Array.isArray(options.modules) ? options.modules.join(",") : options.modules;
    url.searchParams.set("modules", val);
  }
  if (options.lang) {
    url.searchParams.set("lang", options.lang);
  }
  return url.toString();
}

export function mountWindTunnel(container, options) {
  const iframe = document.createElement("iframe");
  iframe.src = buildEmbedUrl(options);
  iframe.style.width = "100%";
  iframe.style.height = "100%";
  iframe.style.border = "0";
  iframe.allow = "webgpu";
  container.replaceChildren(iframe);
  return iframe;
}

export async function callRemoteWorker(endpointUrl, method, params = {}, id = 1) {
  const res = await fetch(endpointUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ jsonrpc: "2.0", id, method, params }),
  });
  if (!res.ok) {
    throw new Error(`GaleCFD RPC HTTP ${res.status}`);
  }
  const json = await res.json();
  if (json.error) {
    throw new Error(`GaleCFD RPC error ${json.error.code}: ${json.error.message}`);
  }
  return json.result;
}
