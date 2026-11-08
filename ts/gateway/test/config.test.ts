import { describe, expect, it } from "vitest";
import { listenAddress } from "../src/config.ts";

describe("listenAddress", () => {
  it("is localhost only on a laptop, where the gateway could be reached from the wifi", () => {
    expect(listenAddress({})).toEqual({ host: "127.0.0.1", port: 3000 });
  });

  it("listens on every interface when hosted, so the platform's proxy can reach it", () => {
    expect(listenAddress({ PORT: "10000" })).toEqual({ host: "0.0.0.0", port: 10000 });
    expect(listenAddress({ RENDER: "true" }).host).toBe("0.0.0.0");
  });

  it("never turns a deploy into an outage: a hosted service with no HOST set still listens publicly", () => {
    expect(listenAddress({ PORT: "10000", RENDER: "true" }).host).toBe("0.0.0.0");
  });

  it("lets HOST decide either way", () => {
    expect(listenAddress({ HOST: "127.0.0.1", PORT: "10000" }).host).toBe("127.0.0.1");
    expect(listenAddress({ HOST: "0.0.0.0" }).host).toBe("0.0.0.0");
  });
});
