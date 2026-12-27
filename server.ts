// The studio page's server. Local only: it refuses other hosts and other sites.
import { existsSync, readFileSync, writeFileSync, mkdirSync, readdirSync } from "node:fs";
const ROOT = import.meta.dir, PORT = 4141, HOSTS = [`127.0.0.1:${PORT}`, `localhost:${PORT}`];
process.chdir(ROOT);
const pages = new Set<ReadableStreamDefaultController>(); let now: any = { open: false }, seen = 0;
const name = (s: unknown) => typeof s === "string" && /^[a-z0-9][a-z0-9_-]{0,60}$/i.test(s) ? s : null;
const read = (p: string) => existsSync(p) ? readFileSync(p, "utf8") : "";
const tell = (m: object) => { for (const p of pages) try { p.enqueue(`data: ${JSON.stringify(m)}\n\n`); } catch { pages.delete(p); } };
const song = () => read("build/current");
setInterval(() => { for (const p of pages) try { p.enqueue(": \n\n"); } catch { pages.delete(p); } }, 5000);
async function mix(m: any) {
  const s = song(), args: string[] = [];
  for (const k of ["mute", "solo"]) if (m[k]) { if (!/^[\w,-]+$/.test(m[k])) throw Error("bad track list"); args.push("--" + k, m[k]); }
  if (!args.length) return tell({ do: "load", song: s, version: +read(`build/${s}/version`) });
  mkdirSync(`build/${s}/preview`, { recursive: true });
  const p = Bun.spawn(["bin/tt", `songs/${s}.song`, `build/${s}/preview`, `build/${s}/vox`, ...args], { stderr: "pipe" });
  if (await p.exited) throw Error(await new Response(p.stderr).text());
  tell({ do: "preview", song: s, mute: m.mute ?? "", solo: m.solo ?? "" });
}
Bun.serve({
  hostname: "127.0.0.1", port: PORT, idleTimeout: 0, maxRequestBodySize: 200e6,
  async fetch(q) {
    const u = new URL(q.url), o = q.headers.get("origin"), J = (x: any, status = 200) => Response.json(x, { status });
    if (!HOSTS.includes(q.headers.get("host") ?? "") || (o && !HOSTS.includes(o.replace("http://", "")))) return J({ error: "refused" }, 403);
    try {
      if (q.method === "POST") {
        if (u.pathname === "/now") { now = { open: true, ...(await q.json() as any) }; seen = Date.now(); return J({}); }
        if (u.pathname === "/cmd") { const m: any = await q.json(); if (m.do === "mix") await mix(m); else tell(m); return J({ pages: pages.size }); }
        if (u.pathname === "/take") {
          const base = name(u.searchParams.get("name")) ?? "take"; let n = 1; while (existsSync(`takes/${base}-${n}.wav`)) n++;
          const b = await q.arrayBuffer(); if (b.byteLength < 1000) return J({ error: "empty recording" }, 400);
          await Bun.write(`takes/${base}-${n}.wav`, b); writeFileSync(`takes/${base}-${n}.json`, JSON.stringify({ song: song(), section: u.searchParams.get("section"), bar: +(u.searchParams.get("bar") ?? 0) }));
          tell({ do: "takes" }); return J({ name: `${base}-${n}` });
        }
        return J({ error: "not found" }, 404);
      }
      if (u.pathname === "/") return new Response(Bun.file("web/index.html"));
      if (u.pathname === "/inter.woff2") return new Response(Bun.file("web/inter.woff2"));
      if (u.pathname === "/now") return J(Date.now() - seen < 4000 ? now : { open: false });
      if (u.pathname === "/events") { let c: ReadableStreamDefaultController; return new Response(new ReadableStream({ start(x) { c = x; pages.add(x); x.enqueue(": \n\n"); }, cancel() { pages.delete(c); } }), { headers: { "content-type": "text/event-stream", "cache-control": "no-store" } }); }
      if (u.pathname === "/state") { const s = song(); return J({ song: s, version: +read(`build/${s}/version`) }); }
      if (u.pathname === "/takes") return J(readdirSync("takes").filter(f => f.endsWith(".wav")).map(f => { let j: any = {}; try { j = JSON.parse(read(`takes/${f.slice(0, -4)}.json`)); } catch {} return { name: f.slice(0, -4), section: j.section, text: j.text }; }));
      let m = u.pathname.match(/^\/take\/([\w-]+)$/); if (m) return new Response(Bun.file(`takes/${m[1]}.wav`));
      m = u.pathname.match(/^\/sound\/(\w+)\/([\w-]+\.wav)$/); if (m && existsSync(`sounds/${m[1]}/${m[2]}`)) return new Response(Bun.file(`sounds/${m[1]}/${m[2]}`), { headers: { "cache-control": "no-store" } });
      m = u.pathname.match(/^\/audio\/([\w-]+)\/(main|preview|a|b)\/(mix\.wav|info\.json)$/);
      if (m) { const f = `build/${m[1]}/${m[2] === "main" ? "" : m[2] + "/"}${m[3]}`; if (existsSync(f)) return new Response(Bun.file(f), { headers: { "cache-control": "no-store" } }); }
      return J({ error: "not found" }, 404);
    } catch (e: any) { return J({ error: String(e.message ?? e) }, 500); }
  },
});
