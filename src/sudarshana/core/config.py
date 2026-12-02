"""Deployment settings: where the workspace disk is mounted, and who this
copy belongs to. Everything here comes from the environment (on Modal, the
.env file via Secret.from_dotenv), so a fork sets its own values in .env and
changes no code."""
import os

# /data on Modal. SUDARSHANA_DATA points it elsewhere for the server runtime
# (infra/runtime/server); it is never set in the Modal app.
VOLUME_PATH = os.environ.get("SUDARSHANA_DATA", "/data")

# The person who runs this copy: named in the prompt, the asks and the
# safety rules. "the owner" when unset, so a fork never speaks as someone else.
OWNER_NAME = os.environ.get("OWNER_NAME", "").strip() or "the owner"

# The owner's timezone (an IANA name), for the "Current time:" line each turn.
OWNER_TIMEZONE = os.environ.get("OWNER_TIMEZONE", "").strip() or "UTC"

# GitHub owner/name of the agent's own source, and of its public site. The
# defaults are upstream's; a fork points them at its own repos.
SOURCE_REPO = os.environ.get("SOURCE_REPO", "").strip() or "rinkesh2010rpp/sudarshana"
SITE_REPO = os.environ.get("SITE_REPO", "").strip() or "rinkesh2010rpp/sudarshana-gateway"

# Sent to OpenRouter as the HTTP-Referer, so usage is attributed to this copy.
PROJECT_URL = f"https://github.com/{SOURCE_REPO}"
