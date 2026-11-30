"""Verify the packaged services on Windows using disposable native MySQL and Redis instances."""

import gzip
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import jwt
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

ROOT = Path(__file__).resolve().parents[1]


def executable(setting, command):
    path = os.getenv(setting) or shutil.which(command)
    if not path:
        raise SystemExit(f"Set {setting} to the path of {command}")
    return Path(path)


java_bin = executable("SUPERBIZ_JAVA", "java")


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


mp, rp, jp = port(), port(), port()
work = Path(tempfile.mkdtemp(prefix="superbiz-commerce-"))
secret = secrets.token_urlsafe(40)
pwd = secrets.token_hex(20)
spans = []
rounds = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            blocks = []
            while True:
                n = int(self.rfile.readline().split(b";")[0].strip(), 16)
                if not n:
                    self.rfile.readline()
                    break
                blocks.append(self.rfile.read(n))
                self.rfile.readline()
            body = b"".join(blocks)
        else:
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if self.path == "/v1/traces":
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            batch = ExportTraceServiceRequest.FromString(body)
            for rs in batch.resource_spans:
                for scope in rs.scope_spans:
                    for span in scope.spans:
                        spans.append(
                            (
                                span.trace_id.hex(),
                                span.name,
                                list(
                                    a.value.string_value
                                    for a in rs.resource.attributes
                                    if a.key == "service.name"
                                ),
                            )
                        )
            self.send_response(200)
            self.send_header("Content-Type", "application/x-protobuf")
            self.end_headers()
            return
        payload = json.loads(body)
        if any(m["role"] == "tool" for m in payload["messages"]):
            observations = [str(m["content"]) for m in payload["messages"] if m["role"] == "tool"]
            answer = "Delivered" if "Delivered" in observations[-1] else "unavailable"
            message = {"role": "assistant", "content": answer}
            reason = "stop"
        else:
            order_id = (
                "3000002"
                if any(
                    "3000002" in str(m.get("content"))
                    for m in payload["messages"]
                    if m["role"] == "user"
                )
                else "3000001"
            )
            tool = next(
                t["function"]["name"]
                for t in payload["tools"]
                if "order" in t["function"]["name"].lower()
            )
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": tool, "arguments": json.dumps({"orderId": order_id})},
                    }
                ],
            }
            reason = "tool_calls"
        rounds.append(reason)
        out = json.dumps(
            {
                "id": "fixture",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "fixture",
                "choices": [{"index": 0, "finish_reason": reason, "message": message}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
fixture = f"http://127.0.0.1:{server.server_port}"
env = dict(
    os.environ,
    COMMERCE_URL=f"http://127.0.0.1:{jp}",
    COMMERCE_PORT=str(jp),
    SUPERBIZ_JWT_SECRET=secret,
    COMMERCE_DB_URL=f"jdbc:mysql://127.0.0.1:{mp}/commerce?useSSL=false&allowPublicKeyRetrieval=true",
    COMMERCE_DB_USER="commerce",
    COMMERCE_DB_PASSWORD=pwd,
    COMMERCE_REDIS="true",
    REDIS_PORT=str(rp),
    SPRING_DATA_REDIS_PORT=str(rp),
    COMMERCE_OTLP="true",
    OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=fixture + "/v1/traces",
    SUPERBIZ_DB_PATH=str(work / "gateway.db"),
    PYTHONUTF8="1",
    DASHSCOPE_API_BASE=fixture + "/v1",
    COMMERCE_FIXTURE_COMPARISON="1",
    COMMERCE_MODEL_ENABLED="true",
    COMMERCE_MODEL_URL=fixture,
    COMMERCE_MODEL_NAME="fixture",
    DASHSCOPE_API_KEY="synthetic-test-fixture",
)
mysql = executable("SUPERBIZ_MYSQLD", "mysqld")
redis = executable("SUPERBIZ_REDIS_SERVER", "redis-server")
mysqlcli = mysql.with_name("mysql.exe")


def run(args, **kwargs):
    return subprocess.run(
        [str(x) for x in args],
        env=env,
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
        **kwargs,
    )


def wait(fn, timeout=60):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            if fn():
                return
        except (OSError, httpx.HTTPError, subprocess.SubprocessError):
            pass
        time.sleep(0.3)
    raise TimeoutError(f"service check failed; logs in {work}")


with ExitStack() as stack:

    def launch(args, log, cwd=work):
        f = stack.enter_context((work / log).open("ab"))
        p = subprocess.Popen(
            list(map(str, args)),
            env=env,
            cwd=cwd,
            stdout=f,
            stderr=f,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        def close():
            if p.poll() is None:
                p.terminate()
                p.wait(15)

        stack.callback(close)
        return p

    init = work / "bootstrap.sql"
    stack.callback(init.unlink, missing_ok=True)
    init.write_text(
        "ALTER USER 'root'@'localhost' IDENTIFIED BY '"
        + secrets.token_hex(32)
        + "';\nCREATE DATABASE commerce;\nCREATE USER 'commerce'@'localhost' IDENTIFIED BY '"
        + pwd
        + "';\nGRANT ALL ON commerce.* TO 'commerce'@'localhost';\n"
    )
    data = "--datadir=" + str(work / "mysql")
    run([mysql, "--no-defaults", "--initialize-insecure", data], capture_output=True)
    launch(
        [
            mysql,
            "--no-defaults",
            data,
            "--console",
            "--bind-address=127.0.0.1",
            f"--port={mp}",
            "--mysqlx=OFF",
            "--init-file=" + str(init),
        ],
        "mysql.log",
    )
    launch(
        [redis, "--bind", "127.0.0.1", "--port", rp, "--save", "", "--appendonly", "no"],
        "redis.log",
    )
    opts = work / "client.cnf"
    stack.callback(opts.unlink, missing_ok=True)
    opts.write_text(f"[client]\nuser=commerce\npassword={pwd}\n")

    def sql(query):
        return run(
            [
                mysqlcli,
                "--defaults-file=" + str(opts),
                "-h127.0.0.1",
                f"-P{mp}",
                "-NB",
                "commerce",
                "-e",
                query,
            ],
            capture_output=True,
            text=True,
        ).stdout.strip()

    wait(lambda: sql("SELECT 1") == "1")
    init.unlink()
    java = launch([java_bin, "-jar", ROOT / "backend-java/target/commerce-3.0.0.jar"], "java.log")

    def up():
        if java.poll() is not None:
            raise RuntimeError(f"Java stopped: {work}/java.log")
        return httpx.get(env["COMMERCE_URL"] + "/actuator/health", timeout=2).is_success

    wait(up, 90)
    with (work / "python.log").open("wb") as pylog:
        try:
            run(
                [sys.executable, "-m", "scripts.verify_commerce"],
                cwd=ROOT,
                stdout=pylog,
                stderr=pylog,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Integration check failed. See {work}/python.log") from exc
    now = int(time.time())
    token = jwt.encode(
        {
            "sub": "103018",
            "role": "customer",
            "iss": "superbiz-gateway",
            "aud": "superbiz-commerce",
            "iat": now,
            "exp": now + 90,
        },
        secret,
        algorithm="HS256",
    )
    result = httpx.post(
        env["COMMERCE_URL"] + "/api/v1/agent/order",
        json={"question": "查询订单3000001"},
        headers={"Authorization": "Bearer " + token},
        timeout=30,
    )
    assert result.is_success and rounds == ["tool_calls", "stop"] * 5, (result.status_code, rounds)
    wait(lambda: sql("SELECT COUNT(*) FROM notifications") == "4")
    # Re-send every event to exercise at-least-once handling.
    sql("UPDATE audit_events SET published=0")
    wait(lambda: sql("SELECT COUNT(*) FROM audit_events WHERE published=0") == "0")
    rediscli = redis.with_name("redis-cli.exe")

    def redis_query(*args):
        return run(
            [rediscli, "-p", rp, "--raw", *args], capture_output=True, text=True
        ).stdout.strip()

    last = redis_query("XREVRANGE", "superbiz:events:v1", "+", "-", "COUNT", "1").splitlines()[0]
    wait(lambda: sql("SELECT last_id FROM stream_offsets WHERE consumer='notifications'") == last)
    assert sql("SELECT COUNT(*) FROM notifications") == "4"
    report_path = ROOT / "reports/commerce-integration.json"
    report = json.loads(report_path.read_text())
    tid = report["trace_id"]
    wait(
        lambda: (
            {name for t, _, names in spans if t == tid for name in names}
            >= {"superbiz-python", "superbiz-commerce"}
        ),
        30,
    )
    report.update(
        mysql=sql("SELECT VERSION()"),
        queue_messages=int(redis_query("XLEN", "superbiz:events:v1")),
        notifications_after_redelivery=4,
        model_fixture_rounds=rounds,
        trace_spans=[s[1:] for s in spans if s[0] == tid],
    )
    if target := os.getenv("SUPERBIZ_BENCHMARK_ORDERS"):
        from scripts.commerce_capacity import check_capacity

        def fetch_sales(dimension):
            now = int(time.time())
            reviewer = jwt.encode(
                {
                    "sub": "support-1",
                    "role": "reviewer",
                    "iss": "superbiz-gateway",
                    "aud": "superbiz-commerce",
                    "iat": now,
                    "exp": now + 90,
                },
                secret,
                algorithm="HS256",
            )
            response = httpx.get(
                env["COMMERCE_URL"] + "/api/v1/analytics/sales",
                params={"dimension": dimension},
                headers={"Authorization": "Bearer " + reviewer},
                timeout=30,
            )
            response.raise_for_status()
            return response.json()

        report["mysql_capacity"] = check_capacity(sql, fetch_sales, int(target))
    if browser_python := os.getenv("SUPERBIZ_BROWSER_PYTHON"):
        gateway_port = port()
        env["WORKBENCH_URL"] = f"http://127.0.0.1:{gateway_port}"
        launch(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(gateway_port),
            ],
            "gateway.log",
            cwd=ROOT,
        )
        wait(lambda: httpx.get(env["WORKBENCH_URL"] + "/ready", timeout=4).is_success, 45)
        for key, role, subject in [
            ("WORKBENCH_BUYER", "customer", "103018"),
            ("WORKBENCH_STAFF", "reviewer", "support-1"),
        ]:
            env[key] = (
                run(
                    [sys.executable, "-m", "scripts.issue_return_token", role, subject],
                    cwd=ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf8",
                )
                .stdout.strip()
                .splitlines()[-1]
            )
        run([browser_python, "-m", "scripts.verify_workbench"], cwd=ROOT)
        report["edge_workbench"] = [
            "create",
            "inspect_tool_trajectory",
            "confirm",
            "review",
            "sales_evidence",
            "customer_refresh",
        ]
    report_path.write_text(json.dumps(report, indent=2))
    print("VERIFIED", report)
    opts.unlink()
server.shutdown()
