import katex from "katex";
import { useMemo } from "react";

export function Tex({ children, block = false, className = "" }: { children: string; block?: boolean; className?: string }) {
  const html = useMemo(
    () => katex.renderToString(children, { displayMode: block, throwOnError: false, strict: "ignore" }),
    [children, block],
  );
  return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
}
