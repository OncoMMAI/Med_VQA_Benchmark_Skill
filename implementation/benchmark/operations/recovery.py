"""Request resumption and failure handling for paired controls."""

from http import HTTPStatus

DENIED = {HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN}
IMAGE_CONDITIONS = {"sighted", "wrong_image"}


def response_status(error):
    """Read the HTTP status from common SDK and HTTP client exceptions."""
    code = getattr(error, "status_code", None) or getattr(error, "code", None)
    response = getattr(error, "response", None)
    if isinstance(response, dict):
        code = code or response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    else:
        code = code or getattr(response, "status_code", None)
    return int(code) if str(code).isdigit() else None



def failure_category(error):
    message = str(error).lower()
    patterns = {
        "access_denied": ("access denied", "permission denied", "request blocked"),
        "image_limit": ("image size", "image dimensions", "image too large", "too many images",
                        "maximum number of images", "image exceeds", "pixels"),
        "schema": ("output_config", "json schema", "response_format", "structured output"),
        "throttling": ("throttl", "rate limit", "too many requests"),
        "context_limit": ("context length", "maximum context", "too many tokens"),
        "request_limit": ("payload too large", "request body size", "request entity too large", "input is too long"),
        "content_filter": ("content filter", "content policy", "safety policy"),
    }
    return next((label for label, terms in patterns.items() if any(t in message for t in terms)),
                "unclassified")



def select_pending(plan, db, model, backend, include_images, allow_api_images,
                   skip_image_datasets, unattempted_only, retry_authorized, single_request,
                   reused, saved, methods):
    """Default to skipping denied requests. Only retry after explicit authorization."""
    failures = list(db.execute("SELECT id, phase, status FROM failures WHERE model=?", (model,)))
    denied = {key for key, _, status in failures if status in DENIED}
    blocked_answers = set(denied)
    if single_request and not retry_authorized:
        raise SystemExit("An access retry requires explicit authorization.")
    if retry_authorized:
        if backend == "vllm" or not (include_images and allow_api_images):
            raise SystemExit("Retrying denied image requests requires explicit API image authorization.")
        eligible = [
            row for row in plan
            if row[1] == model and row[3] in denied and row[3] not in reused
            and row[4]["condition"] in IMAGE_CONDITIONS
            and row[4]["item"]["dataset"] not in skip_image_datasets
            and not saved.get(row[3], (None, None))[1]
        ]
        if single_request:
            plan = [row for row in eligible if methods[row[2]][1] == "direct"
                    and saved.get(row[3], (None, None))[0] is None][:1]
            if not plan:
                raise SystemExit("No eligible denied direct image request was found.")
        blocked_answers.difference_update(row[3] for row in eligible)
    if unattempted_only:
        blocked_answers.update(key for key, _, code in failures if code == HTTPStatus.BAD_REQUEST)
    return plan, blocked_answers


def record_failure(db, error, key, phase, model, method, dataset, backend, jobs, failed, single_request):
    """Save the failure category and stop queued work when access is denied."""
    status = response_status(error)
    category = "access_denied" if status in DENIED else failure_category(error)
    with db:
        db.execute("INSERT OR REPLACE INTO failures VALUES (?,?,?,?,?,?,?)",
                   (key, phase, model, method, dataset, status, category))
    if status in DENIED:
        for queued in jobs:
            queued.cancel()
    if failed <= 5:
        print(phase, type(error).__name__, status, category, flush=True)
    if single_request:
        request_id = getattr(error, "request_id", None)
        if isinstance(request_id, str) and len(request_id) <= 128 and request_id.replace("-", "").isalnum():
            print(f"Provider request ID: {request_id}", flush=True)


def parse_options(parser):
    """Add optional resumption controls to the panel command."""
    parser.add_argument("--skip-prior-bad-requests", action="store_true")
    parser.add_argument("--retry-authorized", action="store_true", help="Retry denied image requests only after access has been restored.")
    parser.add_argument("--single-request", action="store_true", help="Retry one denied direct image request after access is restored.")
    args = parser.parse_args()
    if args.single_request and (not args.model or not args.retry_authorized or args.phase == "extract"):
        parser.error("--single-request requires an API model, --retry-authorized and the answer phase")
    return args
