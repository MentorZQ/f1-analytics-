/**
 * Where the gateway listens.
 *
 * On a laptop it must not be reachable from the rest of the network: the gateway forwards to a Python server that may hold a real
 * API key, so anyone on the same wifi could spend it. On Render the proxy has to reach it on every interface. Render sets PORT
 * (and RENDER) on every web service, so those mean "hosted"; HOST overrides either way.
 */
export function listenAddress(env: Record<string, string | undefined>): { host: string; port: number } {
  const hosted = Boolean(env.PORT || env.RENDER);
  return {
    host: env.HOST || (hosted ? "0.0.0.0" : "127.0.0.1"),
    port: Number(env.PORT ?? 3000),
  };
}
