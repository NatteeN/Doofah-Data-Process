const corsHeaders = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
  "Access-Control-Allow-Headers": "Content-Type",
  "Content-Type": "application/json; charset=utf-8",
};

function jsonResponse(body, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...corsHeaders, ...extraHeaders },
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    const pathname = url.pathname.replace(/\/+$/, "") || "/";

    // CORS preflight
    if (request.method === "OPTIONS") {
      return new Response(null, {
        status: 204,
        headers: corsHeaders,
      });
    }

    // Allow only GET, HEAD and OPTIONS
    if (!["GET", "HEAD"].includes(request.method)) {
      return jsonResponse(
        { status: "method_not_allowed" },
        405,
        { Allow: "GET, HEAD, OPTIONS" }
      );
    }

    // Health check
    if (pathname === "/health") {
      return jsonResponse(
        { status: "ok", service: "doofah-nowcast-api" },
        200,
        { "Cache-Control": "no-store" }
      );
    }

    try {
      // Latest metadata
      if (pathname === "/nowcast/latest") {
        const value = await env.NOWCAST_KV.get(
          "nowcast/latest.json"
        );

        if (value === null) {
          return jsonResponse(
            {
              status: "not_ready",
              message: "Nowcast metadata is not available.",
            },
            503,
            { "Cache-Control": "no-store" }
          );
        }

        return new Response(
          request.method === "HEAD" ? null : value,
          {
            status: 200,
            headers: {
              ...corsHeaders,
              "Cache-Control": "public, max-age=30",
            },
          }
        );
      }

      // Individual Nowcast files
      if (!pathname.startsWith("/nowcast/")) {
        return jsonResponse(
          { status: "not_found", path: pathname },
          404
        );
      }

      const filename = pathname.slice("/nowcast/".length);

      // Accept filenames only, not nested paths
      if (
        !filename ||
        filename.includes("/") ||
        filename.includes("..") ||
        filename.includes("\\") ||
        !filename.endsWith(".json") &&
          !filename.endsWith(".geojson")
      ) {
        return jsonResponse(
          { status: "not_found", path: pathname },
          404
        );
      }

      // Read this file's KV key directly.
      // Do not load or parse a large bundle.
      const key = `nowcast/${filename}`;
      const value = await env.NOWCAST_KV.get(key);

      if (value === null) {
        return jsonResponse(
          {
            status: "not_found",
            filename,
            key,
          },
          404,
          { "Cache-Control": "no-store" }
        );
      }

      return new Response(
        request.method === "HEAD" ? null : value,
        {
          status: 200,
          headers: {
            ...corsHeaders,
            "Cache-Control": "public, max-age=60",
          },
        }
      );
    } catch (error) {
      console.error("Nowcast KV read failed:", error);

      return jsonResponse(
        {
          status: "internal_error",
          message: "Unable to read Nowcast data.",
        },
        500,
        { "Cache-Control": "no-store" }
      );
    }
  },
};
