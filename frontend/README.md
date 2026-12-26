# InterviewAI frontend

Separate Next.js App Router frontend for the existing FastAPI AI Interviewer.
The backend remains unchanged.

## Requirements

- Node.js 20.9+
- npm
- The existing FastAPI service running

## Local development

```bash
cd frontend
cp .env.example .env.local
# Set BACKEND_URL to the origin of your FastAPI service.
npm install
npm run dev
```

Open http://localhost:3000.

All browser API calls go through `/api/backend/*`. The Next.js route handler
forwards the request (including the HttpOnly session cookie) to `BACKEND_URL`
and forwards response cookies back to the browser. This keeps browser calls
same-origin and avoids exposing the session token to JavaScript.

## Production

Set `BACKEND_URL` in the Next.js runtime environment. Put the Next.js app and
FastAPI service behind the same public origin, routing `/api/backend/*` through
Next.js. The API proxy is intended to be the public browser-facing path; do not
expose FastAPI on a separate browser origin unless you separately configure
cookie and CSRF protections.

## Notes

- Interview round identity and unsent answer drafts are stored in browser
  localStorage so refreshes can resume the current round.
- Answers are cleared from the local draft only after the API accepts them.
- Submission uses an idempotency key and reuses it if a request fails before
  the client receives a successful response.
- Scores and per-question feedback are requested only from the finished-round
  result endpoint.
- Admin navigation is hidden for non-admin users and the question bank page
  checks `is_admin` from `/auth/me` before rendering.
