"""Request resumption and failure handling for paired controls."""

def failure_category(error):
    message = str(error).lower()
    patterns = {
        "firewall": ("firewall", "request blocked"),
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
    blocked_answers = {r[0] for r in db.execute(
        "SELECT id FROM failures WHERE phase='answer' AND status=403"
    )}
    if retry_authorized:
        if backend != "openai" or not (include_images and allow_api_images):
            raise SystemExit("Retrying denied requests requires an authorized Azure image run.")
        if single_request:
            previous_firewall = {k for k, in db.execute(
                "SELECT id FROM failures WHERE model=? AND phase='answer' AND status=403 AND category='firewall'",
                (model,),
            )}
            plan = [
                row for row in plan
                if row[1] == model and row[3] in previous_firewall
                and row[3] not in reused and saved.get(row[3], (None, None))[0] is None
                and methods[row[2]][1] == "direct"
                and row[4]["item"]["dataset"] not in skip_image_datasets
            ][:1]
            if not plan:
                raise SystemExit("No previously blocked direct image request is available for the Azure probe.")
        blocked_answers.clear()
    if unattempted_only:
        blocked_answers.update(r[0] for r in db.execute(
            "SELECT id FROM failures WHERE phase='answer' AND model=? AND status=400", (model,)
        ))
    return plan, blocked_answers


def record_failure(db, error, key, phase, model, method, dataset, backend, jobs, failed, single_request):
    """Save the failure category and stop queued work when access is denied."""
    status = getattr(error, "status_code", None)
    category = failure_category(error)
    with db:
        db.execute("INSERT OR REPLACE INTO failures VALUES (?,?,?,?,?,?,?)",
                   (key, phase, model, method, dataset, status, category))
    if backend == "openai" and status == 403:
        for queued in jobs:
            queued.cancel()
    if failed <= 5:
        print(phase, type(error).__name__, status, category, flush=True)
    if single_request:
        request_id = getattr(error, "request_id", None)
        if isinstance(request_id, str) and len(request_id) <= 128 and request_id.replace("-", "").isalnum():
            print(f"Azure request ID: {request_id}", flush=True)


def parse_options(parser):
    """Add optional resumption controls to the panel command."""
    parser.add_argument("--skip-prior-bad-requests", action="store_true")
    parser.add_argument("--retry-authorized", action="store_true", help="Retry denied Azure image requests only after access has been restored.")
    parser.add_argument("--single-request", action="store_true", help="Retry one previously firewall-blocked direct request.")
    args = parser.parse_args()
    if args.single_request and (args.model != "gpt52" or not args.retry_authorized or args.phase == "extract"):
        parser.error("--single-request requires --model gpt52 --retry-authorized and the answer phase")
    return args
