import { transformWithOxc } from "vite";

// TypeScript to plain JavaScript for the tests, with the compiler Vite builds
// the app with. TypeScript 7 has no JavaScript API (no transpileModule), so
// the tests no longer load "typescript" themselves. Imports used only as
// types are dropped, as they are in the app's build.
export async function transpile(source, filename = "module.ts") {
  const { code } = await transformWithOxc(source, filename, { target: "es2022" });
  return { outputText: code };
}
