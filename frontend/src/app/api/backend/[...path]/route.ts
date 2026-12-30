import { NextRequest, NextResponse } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

async function proxy(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  const origin = process.env.NEXT_PUBLIC_API_URL;
  if (!origin) return NextResponse.json({ detail: "BACKEND_URL is not configured" }, { status: 500 });
  const upstreamUrl = new URL(`/${path.map(encodeURIComponent).join("/")}${request.nextUrl.search}`, origin);
  const headers = new Headers(request.headers);
  headers.delete("host");
  headers.delete("connection");
  headers.delete("content-length");
  const hasBody = !["GET", "HEAD"].includes(request.method);
  const upstream = await fetch(upstreamUrl, { method: request.method, headers, body: hasBody ? await request.arrayBuffer() : undefined, redirect: "manual", cache: "no-store" });
  const outHeaders = new Headers();
  for (const name of ["content-type", "cache-control", "content-disposition", "www-authenticate"]) {
    const value = upstream.headers.get(name); if (value) outHeaders.set(name, value);
  }
  const cookie = upstream.headers.get("set-cookie");
  if (cookie) outHeaders.set("set-cookie", cookie);
  return new NextResponse(upstream.body, { status: upstream.status, headers: outHeaders });
}
export { proxy as GET, proxy as POST, proxy as PUT, proxy as PATCH, proxy as DELETE, proxy as OPTIONS };
