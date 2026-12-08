export type GaleProfile = "external-aero" | "internal-cooling" | "lab-2d" | "custom";
export type GaleModuleId =
  | "internal"
  | "transport"
  | "thermal"
  | "analytics"
  | "multiphase"
  | "rotors"
  | "rarefied"
  | "fsi"
  | "opt";

export interface GaleEmbedOptions {
  /** Base URL where the Trunk-built GaleCFD WebGPU dist artifacts are hosted. */
  baseUrl: string;
  /** Initial task profile (default `"external-aero"`). */
  profile?: GaleProfile;
  /** Explicit comma-separated physics module list (or `"none"` / `"all"`). */
  modules?: GaleModuleId[] | "none" | "all";
  /** Initial UI locale code from GaleCFD's 25-language catalog (e.g. `"en"`, `"ru"`, `"zh-CN"`). */
  lang?: string;
}

export interface GaleRpcRequest {
  jsonrpc: "2.0";
  id: number | string;
  method: "galecfd.version" | "galecfd.atmosphere" | "galecfd.fluid" | "galecfd.run_case";
  params?: Record<string, unknown>;
}

/** Builds a clean GaleCFD WebGPU embed URL with profile, module, and language query flags. */
export function buildEmbedUrl(options: GaleEmbedOptions): string;

/** Mounts an interactive GaleCFD WebGPU iframe inside `container` and returns the iframe element. */
export function mountWindTunnel(
  container: HTMLElement,
  options: GaleEmbedOptions
): HTMLIFrameElement;

/** Calls a headless GaleCFD JSON-RPC 2.0 worker (`galecfd-cli --serve-rpc`). */
export function callRemoteWorker(
  endpointUrl: string,
  method: GaleRpcRequest["method"],
  params?: Record<string, unknown>,
  id?: number | string
): Promise<Record<string, unknown>>;
