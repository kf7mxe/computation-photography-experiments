#!/bin/bash
# Start everything needed for testing
# Usage: ./testing/start-all.sh

set -e
cd "$(dirname "$0")/.."

echo "=== Starting Test Environment ==="
echo ""

# Start backend
echo "--- Backend ---"
./testing/start-backend.sh
echo ""

# Start frontend
echo "--- Frontend ---"
./testing/start-frontend.sh
echo ""

echo "=== Test Environment Ready ==="
echo ""
echo "Backend:  http://localhost:8081"
echo "Frontend: http://localhost:8941"
echo ""
echo "Quick API test (through the vite proxy):"
echo "  curl -s http://localhost:8941/api/meta/health"
echo "  curl -s -H \"Authorization: Bearer \$(cat testing/.admin-token)\" http://localhost:8941/api/auth/session/self"
echo ""
echo "To stop everything:"
echo "  ./testing/stop-all.sh"
