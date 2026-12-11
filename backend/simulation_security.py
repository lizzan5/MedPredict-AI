
import math
import time

from collections import deque
from contextlib import contextmanager
from threading import Lock, BoundedSemaphore

from fastapi import HTTPException, Request

from backend.config_v2 import (
    ENABLE_CUSTOM_SIMULATION,
    SIMULATION_RATE_LIMIT,
    SIMULATION_RATE_WINDOW_SECONDS,
    SIMULATION_MAX_CONCURRENT_REQUESTS,
    SIMULATION_MAX_REQUEST_BYTES
)


# --------------------------------------------------
# 1. Simulation rate limiter
# --------------------------------------------------

class SimulationRateLimiter:

    def __init__(self, limit, window_seconds):

        if limit < 1 or window_seconds <= 0:
            raise ValueError("Invalid rate limit settings.")

        self.limit = limit
        self.window_seconds = window_seconds

        self.requests = deque()

        self.lock = Lock()

    def check(self):

        with self.lock:

            now = time.monotonic()

            cutoff = now - self.window_seconds

            while (
                self.requests
                and self.requests[0] <= cutoff
            ):

                self.requests.popleft()

            if len(self.requests) >= self.limit:

                retry_after = max(
                    1,
                    math.ceil(
                        self.window_seconds
                        - (now - self.requests[0])
                    )
                )

                raise HTTPException(
                    status_code=429,
                    detail=(
                        "Simulation request limit reached. "
                        "Please try again later."
                    ),
                    headers={
                        "Retry-After": str(retry_after)
                    }
                )

            self.requests.append(now)

    def reset(self):

        with self.lock:

            self.requests.clear()


# --------------------------------------------------
# 2. Concurrent simulation protection
# --------------------------------------------------

class SimulationConcurrencyLimiter:

    def __init__(self, max_concurrent):

        if max_concurrent < 1:
            raise ValueError("Invalid concurrency limit.")

        self.semaphore = BoundedSemaphore(
            max_concurrent
        )

    @contextmanager
    def acquire(self):

        acquired = self.semaphore.acquire(
            blocking=False
        )

        if not acquired:

            raise HTTPException(
                status_code=503,
                detail=(
                    "The simulation engine is busy. "
                    "Please try again shortly."
                ),
                headers={
                    "Retry-After": "3"
                }
            )

        try:

            yield

        finally:

            self.semaphore.release()


# --------------------------------------------------
# 3. Global security instances
# --------------------------------------------------

simulation_rate_limiter = SimulationRateLimiter(
    limit=SIMULATION_RATE_LIMIT,
    window_seconds=SIMULATION_RATE_WINDOW_SECONDS
)

simulation_concurrency_limiter = (
    SimulationConcurrencyLimiter(
        max_concurrent=(
            SIMULATION_MAX_CONCURRENT_REQUESTS
        )
    )
)


# --------------------------------------------------
# 4. Simulation availability
# --------------------------------------------------

def ensure_simulation_enabled():

    if not ENABLE_CUSTOM_SIMULATION:

        raise HTTPException(
            status_code=403,
            detail="Custom simulation is disabled."
        )


# --------------------------------------------------
# 5. Request size validation
# --------------------------------------------------

def validate_request_size(size):

    if size > SIMULATION_MAX_REQUEST_BYTES:

        raise HTTPException(
            status_code=413,
            detail=(
                "Simulation request exceeds "
                "the maximum allowed size."
            )
        )


# --------------------------------------------------
# 6. Secure request body reader
# --------------------------------------------------

async def read_simulation_body(request: Request):

    content_type = (
        request.headers
        .get("content-type", "")
        .split(";")[0]
        .strip()
        .lower()
    )

    if content_type != "application/json":

        raise HTTPException(
            status_code=415,
            detail="Only JSON requests are supported."
        )

    content_encoding = (
        request.headers
        .get("content-encoding", "identity")
        .strip()
        .lower()
    )

    if content_encoding != "identity":

        raise HTTPException(
            status_code=415,
            detail="Compressed requests are not supported."
        )

    content_length = request.headers.get(
        "content-length"
    )

    if content_length is not None:

        try:

            declared_size = int(content_length)

            if declared_size < 0:
                raise ValueError()

        except ValueError:

            raise HTTPException(
                status_code=400,
                detail="Invalid Content-Length header."
            )

        validate_request_size(declared_size)

    body = bytearray()

    async for chunk in request.stream():

        validate_request_size(
            len(body) + len(chunk)
        )

        body.extend(chunk)

    if not body:

        raise HTTPException(
            status_code=400,
            detail="Request body cannot be empty."
        )

    return bytes(body)


# --------------------------------------------------
# 7. Security configuration
# --------------------------------------------------

def get_simulation_security_config():

    return {
        "rate_limit": SIMULATION_RATE_LIMIT,

        "rate_window_seconds":
            SIMULATION_RATE_WINDOW_SECONDS,

        "max_concurrent_requests":
            SIMULATION_MAX_CONCURRENT_REQUESTS,

        "max_request_bytes":
            SIMULATION_MAX_REQUEST_BYTES
    }


# --------------------------------------------------
# 8. Security tests
# --------------------------------------------------

if __name__ == "__main__":

    import asyncio

    print("=" * 60)
    print("MEDPREDICT AI - SIMULATION SECURITY")
    print("=" * 60)

    passed = 0
    failed = 0

    def check(name, condition):

        global passed, failed

        if condition:

            print(f"[PASS] {name}")
            passed += 1

        else:

            print(f"[FAIL] {name}")
            failed += 1

    def expect_error(name, function, status_code):

        try:

            function()

            check(name, False)

        except HTTPException as error:

            check(
                name,
                error.status_code == status_code
            )

    # ----------------------------------------------
    # Test 1: Rate limiting
    # ----------------------------------------------

    print("\n1. RATE LIMITING")

    limiter = SimulationRateLimiter(
        limit=3,
        window_seconds=60
    )

    for _ in range(3):

        limiter.check()

    check(
        "Three requests accepted",
        len(limiter.requests) == 3
    )

    expect_error(
        "Excessive requests rejected",
        limiter.check,
        429
    )

    limiter.reset()

    limiter.check()

    check(
        "Rate limiter reset successful",
        len(limiter.requests) == 1
    )

    short_limiter = SimulationRateLimiter(
        limit=1,
        window_seconds=0.1
    )

    short_limiter.check()

    time.sleep(0.15)

    short_limiter.check()

    check(
        "Expired requests removed",
        len(short_limiter.requests) == 1
    )

    # ----------------------------------------------
    # Test 2: Concurrent requests
    # ----------------------------------------------

    print("\n2. CONCURRENT REQUEST PROTECTION")

    concurrency = SimulationConcurrencyLimiter(
        max_concurrent=1
    )

    def attempt_concurrent_request():

        with concurrency.acquire():

            pass

    with concurrency.acquire():

        check(
            "First simulation accepted",
            True
        )

        expect_error(
            "Concurrent simulation rejected",
            attempt_concurrent_request,
            503
        )

    with concurrency.acquire():

        check(
            "Simulation slot released",
            True
        )

    try:

        with concurrency.acquire():

            raise RuntimeError("Test exception")

    except RuntimeError:

        pass

    with concurrency.acquire():

        check(
            "Simulation slot released after exception",
            True
        )

    # ----------------------------------------------
    # Test 3: Request size
    # ----------------------------------------------

    print("\n3. REQUEST SIZE VALIDATION")

    validate_request_size(1024)

    check(
        "Small request accepted",
        True
    )

    validate_request_size(
        SIMULATION_MAX_REQUEST_BYTES
    )

    check(
        "Maximum permitted request accepted",
        True
    )

    expect_error(
        "Oversized request rejected",
        lambda: validate_request_size(
            SIMULATION_MAX_REQUEST_BYTES + 1
        ),
        413
    )

    # ----------------------------------------------
    # Test 4: Request body validation
    # ----------------------------------------------

    print("\n4. REQUEST BODY VALIDATION")

    def make_request(chunks, headers):

        messages = deque()

        for index, chunk in enumerate(chunks):

            messages.append({
                "type": "http.request",
                "body": chunk,
                "more_body": index < len(chunks) - 1
            })

        async def receive():

            if messages:

                return messages.popleft()

            return {
                "type": "http.disconnect"
            }

        scope = {
            "type": "http",
            "method": "POST",
            "path": "/simulation",
            "headers": [
                (
                    key.lower().encode(),
                    value.encode()
                )
                for key, value in headers.items()
            ]
        }

        return Request(
            scope,
            receive=receive
        )

    def read_body(chunks, headers):

        request = make_request(
            chunks,
            headers
        )

        return asyncio.run(
            read_simulation_body(request)
        )

    json_headers = {
        "content-type": "application/json"
    }

    body = read_body(
        [b'{"age":25}'],
        json_headers
    )

    check(
        "JSON body accepted",
        body == b'{"age":25}'
    )

    expect_error(
        "Non-JSON request rejected",
        lambda: read_body(
            [b"example"],
            {"content-type": "text/plain"}
        ),
        415
    )

    expect_error(
        "Compressed request rejected",
        lambda: read_body(
            [b"example"],
            {
                **json_headers,
                "content-encoding": "gzip"
            }
        ),
        415
    )

    expect_error(
        "Invalid Content-Length rejected",
        lambda: read_body(
            [b"{}"],
            {
                **json_headers,
                "content-length": "invalid"
            }
        ),
        400
    )

    expect_error(
        "Negative Content-Length rejected",
        lambda: read_body(
            [b"{}"],
            {
                **json_headers,
                "content-length": "-1"
            }
        ),
        400
    )

    expect_error(
        "Oversized declared body rejected",
        lambda: read_body(
            [b"{}"],
            {
                **json_headers,
                "content-length": str(
                    SIMULATION_MAX_REQUEST_BYTES + 1
                )
            }
        ),
        413
    )

    expect_error(
        "Oversized streamed body rejected",
        lambda: read_body(
            [
                b"x" * SIMULATION_MAX_REQUEST_BYTES,
                b"x"
            ],
            json_headers
        ),
        413
    )

    expect_error(
        "Empty request rejected",
        lambda: read_body(
            [b""],
            json_headers
        ),
        400
    )

    # ----------------------------------------------
    # Test 5: Configuration
    # ----------------------------------------------

    print("\n5. SECURITY CONFIGURATION")

    config = get_simulation_security_config()

    check(
        "Rate limit configured",
        config["rate_limit"] == 10
    )

    check(
        "Rate window configured",
        config["rate_window_seconds"] == 60
    )

    check(
        "Concurrency limit configured",
        config["max_concurrent_requests"] == 1
    )

    check(
        "Request size limit configured",
        config["max_request_bytes"] == 32768
    )

    if ENABLE_CUSTOM_SIMULATION:

        ensure_simulation_enabled()

        check(
            "Simulation availability verified",
            True
        )

    else:

        expect_error(
            "Disabled simulation rejected",
            ensure_simulation_enabled,
            403
        )

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    total = passed + failed

    print("\n" + "=" * 60)
    print("SIMULATION SECURITY TEST SUMMARY")
    print("=" * 60)

    print(f"Total tests : {total}")
    print(f"Passed      : {passed}")
    print(f"Failed      : {failed}")

    print(
        f"Success rate: "
        f"{passed / total * 100:.2f}%"
    )

    print("=" * 60)

    if failed == 0:

        print("ALL SECURITY TESTS PASSED")

    else:

        print("SECURITY TESTS FAILED")

        raise SystemExit(1)

    print("=" * 60)
