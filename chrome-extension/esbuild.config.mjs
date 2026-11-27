import * as esbuild from "esbuild";
import { cpSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const distDir = resolve(__dirname, "dist");
const watchMode = process.argv.includes("--watch");

function copyStaticAssets() {
  mkdirSync(distDir, { recursive: true });
  cpSync(resolve(__dirname, "manifest.json"), resolve(distDir, "manifest.json"));
  cpSync(resolve(__dirname, "public", "sidepanel.html"), resolve(distDir, "sidepanel.html"));
  cpSync(resolve(__dirname, "public", "permissions.html"), resolve(distDir, "permissions.html"));
  cpSync(
    resolve(__dirname, "src", "sidepanel", "sidepanel.css"),
    resolve(distDir, "sidepanel.css")
  );
}

const commonOptions = {
  bundle: true,
  sourcemap: true,
  target: ["chrome116"],
  logLevel: "info",
};

const configs = [
  {
    ...commonOptions,
    entryPoints: [resolve(__dirname, "src", "background", "background.ts")],
    outfile: resolve(distDir, "background.js"),
    format: "esm",
  },
  {
    ...commonOptions,
    entryPoints: [resolve(__dirname, "src", "content", "content-meet.ts")],
    outfile: resolve(distDir, "content-meet.js"),
    format: "iife",
  },
  {
    ...commonOptions,
    entryPoints: [resolve(__dirname, "src", "sidepanel", "main.ts")],
    outfile: resolve(distDir, "sidepanel.js"),
    format: "esm",
  },
  {
    ...commonOptions,
    entryPoints: [resolve(__dirname, "src", "worklet", "pcm-worklet.ts")],
    outfile: resolve(distDir, "pcm-worklet.js"),
    format: "iife",
  },
  {
    ...commonOptions,
    entryPoints: [resolve(__dirname, "src", "permissions", "permissions.ts")],
    outfile: resolve(distDir, "permissions.js"),
    format: "esm",
  },
];

copyStaticAssets();

if (watchMode) {
  const contexts = await Promise.all(configs.map((cfg) => esbuild.context(cfg)));
  await Promise.all(contexts.map((ctx) => ctx.watch()));
  console.log("[Fluencieer] Watching chrome-extension sources...");
} else {
  await Promise.all(configs.map((cfg) => esbuild.build(cfg)));
  console.log("[Fluencieer] Built 4 core bundles + permissions helper into dist/");
}
