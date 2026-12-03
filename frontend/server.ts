import dotenv from "dotenv";
import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import { fileURLToPath } from "url";
import { getWeatherForNursery, WeatherRequestError } from "./src/server/weather";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

dotenv.config({ path: path.join(process.cwd(), ".env.local") });
dotenv.config();

const DEFAULT_DEV_ORIGINS = new Set([
  "http://localhost:3000",
  "http://localhost:5173",
  "http://127.0.0.1:3000",
  "http://127.0.0.1:5173",
]);
const DEFAULT_PROD_ORIGINS = new Set([
  "https://plantiq.ktwr.in",
  "https://www.plantiq.ktwr.in",
]);
const DEFAULT_ALLOWED_HOSTS = new Set([
  "plantiq.ktwr.in",
  "www.plantiq.ktwr.in",
  "localhost",
  "127.0.0.1",
]);

const RATE_LIMIT_WINDOW_MS = 60 * 1000;
const API_RATE_LIMIT_MAX_REQUESTS = 120;
const WEATHER_RATE_LIMIT_MAX_REQUESTS = 60;

type RateLimitEntry = {
  count: number;
  resetAt: number;
};

function getAllowedOrigins(): Set<string> {
  const configuredOrigins = (process.env.ALLOWED_ORIGINS || process.env.APP_ORIGIN || "")
    .split(",")
    .map((origin) => origin.trim())
    .filter(Boolean);

  return new Set([...DEFAULT_DEV_ORIGINS, ...DEFAULT_PROD_ORIGINS, ...configuredOrigins]);
}

function getAllowedHosts(): Set<string> {
  const configuredHosts = (process.env.ALLOWED_HOSTS || "")
    .split(",")
    .map((host) => host.trim().toLowerCase())
    .filter(Boolean);

  return new Set([...DEFAULT_ALLOWED_HOSTS, ...configuredHosts]);
}

function normalizeHostHeader(value: string | undefined): string {
  return (value || "").split(":")[0].trim().toLowerCase();
}

function getSecurityPolicy() {
  const isDev = process.env.NODE_ENV !== "production";

  return [
    "default-src 'self'",
    "base-uri 'self'",
    "frame-ancestors 'none'",
    "form-action 'self'",
    "object-src 'none'",
    isDev ? "script-src 'self' 'unsafe-inline' 'unsafe-eval'" : "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob: https:",
    "font-src 'self' data: https:",
    "connect-src 'self' https://*.supabase.co https://api.open-meteo.com ws://localhost:* ws://127.0.0.1:* http://localhost:* http://127.0.0.1:*",
    "frame-src 'none'",
    "media-src 'self' data: blob:",
    "upgrade-insecure-requests",
  ].join("; ");
}

function applySecurityHeaders(res: express.Response) {
  res.setHeader("Content-Security-Policy", getSecurityPolicy());
  res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
  res.setHeader("Cross-Origin-Resource-Policy", "same-origin");
  res.setHeader("Permissions-Policy", "camera=(), geolocation=(), microphone=()");
  res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
  res.setHeader("Strict-Transport-Security", "max-age=31536000; includeSubDomains");
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("X-Frame-Options", "DENY");
  res.setHeader("X-Permitted-Cross-Domain-Policies", "none");
}

function createRateLimiter(limit: number) {
  const bucket = new Map<string, RateLimitEntry>();

  return (req: express.Request, res: express.Response): boolean => {
    const key = req.ip || req.socket.remoteAddress || "unknown";
    const now = Date.now();
    const current = bucket.get(key);

    if (!current || current.resetAt <= now) {
      bucket.set(key, {
        count: 1,
        resetAt: now + RATE_LIMIT_WINDOW_MS,
      });
      return true;
    }

    if (current.count >= limit) {
      res.setHeader("Retry-After", String(Math.ceil((current.resetAt - now) / 1000)));
      res.status(429).json({
        error: {
          code: "RATE_LIMITED",
          message: "Too many requests. Please try again shortly.",
          retryable: true,
        },
      });
      return false;
    }

    current.count += 1;
    bucket.set(key, current);
    return true;
  };
}

const enforceApiRateLimit = createRateLimiter(API_RATE_LIMIT_MAX_REQUESTS);
const enforceWeatherRateLimit = createRateLimiter(WEATHER_RATE_LIMIT_MAX_REQUESTS);

function rejectDangerousMethods(req: express.Request, res: express.Response): boolean {
  if (req.method === "TRACE" || req.method === "TRACK") {
    res.sendStatus(405);
    return true;
  }

  return false;
}

function rejectDisallowedHost(req: express.Request, res: express.Response, allowedHosts: Set<string>): boolean {
  const host = normalizeHostHeader(req.headers.host);
  if (!host || !allowedHosts.has(host)) {
    res.status(400).json({
      error: {
        code: "INVALID_HOST",
        message: "Unrecognized host header",
        retryable: false,
      },
    });
    return true;
  }

  return false;
}

function rejectUnexpectedOrigin(req: express.Request, res: express.Response, allowedOrigins: Set<string>): boolean {
  const origin = req.headers.origin;
  if (origin && !allowedOrigins.has(origin)) {
    res.status(403).json({
      error: {
        code: "ORIGIN_FORBIDDEN",
        message: "Origin is not allowed",
        retryable: false,
      },
    });
    return true;
  }

  return false;
}

function setAllowedOrigin(origin: string | undefined, allowedOrigins: Set<string>, res: express.Response) {
  if (origin && allowedOrigins.has(origin)) {
    res.setHeader("Access-Control-Allow-Origin", origin);
    res.setHeader("Vary", "Origin");
  }
}

function setNoCacheHeaders(res: express.Response) {
  res.setHeader("Cache-Control", "no-store, max-age=0");
  res.setHeader("Pragma", "no-cache");
}

function setStaticDocumentHeaders(res: express.Response) {
  res.setHeader("Cache-Control", "no-store, max-age=0");
}

function setStaticAssetHeaders(res: express.Response) {
  res.setHeader("Cache-Control", "public, max-age=31536000, immutable");
}

async function startServer() {
  const app = express();
  const PORT = Number(process.env.PORT || 3000);
  const allowedOrigins = getAllowedOrigins();
  const allowedHosts = getAllowedHosts();

  app.disable("x-powered-by");
  app.set("trust proxy", 1);

  app.use((req, res, next) => {
    applySecurityHeaders(res);

    if (rejectDangerousMethods(req, res)) {
      return;
    }

    if (rejectDisallowedHost(req, res, allowedHosts)) {
      return;
    }

    if (rejectUnexpectedOrigin(req, res, allowedOrigins)) {
      return;
    }

    setAllowedOrigin(req.headers.origin, allowedOrigins, res);
    res.setHeader("Access-Control-Allow-Headers", "Authorization, Content-Type");
    res.setHeader("Access-Control-Allow-Methods", "GET,OPTIONS");

    if (req.method === "OPTIONS") {
      res.sendStatus(204);
      return;
    }

    next();
  });

  app.use("/api", (req, res, next) => {
    setNoCacheHeaders(res);
    if (!enforceApiRateLimit(req, res)) {
      return;
    }

    next();
  });

  app.use(express.json({ limit: "32kb" }));

  app.get("/api/health", (req, res) => {
    res.json({ status: "ok", message: "PlantIQ API is running" });
  });

  app.get("/api/weather", async (req, res) => {
    if (!enforceWeatherRateLimit(req, res)) {
      return;
    }

    const authorization = req.headers.authorization;
    const accessToken = authorization?.startsWith("Bearer ") ? authorization.slice(7).trim() : "";
    const nurseryId = typeof req.query.nursery_id === "string" ? req.query.nursery_id : undefined;
    const forceRefresh = req.query.force_refresh === "1" || req.query.force_refresh === "true";

    if (!accessToken) {
      res.status(401).json({
        error: {
          code: "UNAUTHENTICATED",
          message: "Authentication required",
          retryable: false,
        },
      });
      return;
    }

    try {
      const weather = await getWeatherForNursery({
        accessToken,
        requestedNurseryId: nurseryId,
        forceRefresh,
      });

      setNoCacheHeaders(res);
      res.json(weather);
    } catch (error) {
      if (error instanceof WeatherRequestError) {
        res.status(error.statusCode).json({
          error: {
            code: error.code,
            message: error.message,
            retryable: error.retryable,
          },
        });
        return;
      }

      console.error("Unexpected weather endpoint error:", error);
      res.status(500).json({
        error: {
          code: "INTERNAL_ERROR",
          message: "Unable to fetch weather at the moment",
          retryable: true,
        },
      });
    }
  });

  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use("/assets", express.static(path.join(distPath, "assets"), {
      setHeaders: setStaticAssetHeaders,
    }));
    app.use(express.static(distPath, {
      index: false,
      setHeaders: setStaticDocumentHeaders,
    }));
    app.get("*", (req, res) => {
      setStaticDocumentHeaders(res);
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
