#!/bin/bash
# starts the server, sends the drift demo, then load tests with 1, 10, 50, 100 users
# run from repo root inside the venv
set -e
rm -f lab10/logs/requests.jsonl
LOG_PATH=lab10/logs/requests.jsonl uvicorn app:app --app-dir lab10/src --port 8765 --log-level warning &
SERVER=$!
sleep 4
python lab10/src/simulate.py
python lab10/src/drift.py
kill $SERVER
wait $SERVER 2>/dev/null || true

# the load test writes to another log so the demo log stays small
LOG_PATH=/tmp/loadtest_requests.jsonl uvicorn app:app --app-dir lab10/src --port 8765 --log-level warning &
SERVER=$!
sleep 4
for users in 1 10 50 100; do
    locust -f lab10/src/locustfile.py --headless -u $users -r $users -t 30s \
        --host http://127.0.0.1:8765 --csv lab10/results/load_$users --only-summary --loglevel ERROR >/dev/null 2>&1 || true
    echo "done $users users"
done
kill $SERVER
