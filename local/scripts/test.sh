#!/usr/bin/env bash
# ============================================================
# Quick test script — verifies local Docker stack is working
# Usage: ./scripts/test.sh
# ============================================================
set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

pass() { echo -e "${GREEN}[PASS]${NC} $1"; }
fail() { echo -e "${RED}[FAIL]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }

echo "============================================================"
echo "  meshify3D — Local Stack Tests"
echo "============================================================"
echo ""

FAILED=0

# ─── Test 1: Azure Functions health ───
echo "Testing Azure Functions (http://localhost:7071)..."
if curl -sf http://localhost:7071/api/health >/dev/null 2>&1; then
    HEALTH=$(curl -s http://localhost:7071/api/health)
    pass "Azure Functions /api/health → $HEALTH"
else
    fail "Azure Functions not responding on port 7071"
    FAILED=$((FAILED + 1))
fi

# ─── Test 2: Homepage ───
if curl -sf http://localhost:7071/api/ >/dev/null 2>&1; then
    pass "Homepage /api/ returns HTML"
else
    fail "Homepage not accessible"
    FAILED=$((FAILED + 1))
fi

# ─── Test 3: Info endpoint ───
if curl -sf http://localhost:7071/api/info >/dev/null 2>&1; then
    INFO=$(curl -s http://localhost:7071/api/info)
    pass "/api/info → $INFO"
else
    warn "/api/info not responding (non-critical)"
fi

# ─── Test 4: Azurite storage ───
echo ""
echo "Testing Azurite (http://localhost:10000)..."
if curl -sf http://localhost:10000/ >/dev/null 2>&1; then
    pass "Azurite blob storage responding"
else
    warn "Azurite not responding on port 10000"
fi

# ─── Test 5: NeRF server (optional — needs GPU) ───
echo ""
echo "Testing NeRF server (http://localhost:8765)..."
if curl -sf http://localhost:8765/health >/dev/null 2>&1; then
    NERF_HEALTH=$(curl -s http://localhost:8765/health)
    pass "NeRF server /health → responsive"
    
    # Check GPU info
    GPU_NAME=$(echo "$NERF_HEALTH" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('gpu',{}).get('gpu_name','unknown'))" 2>/dev/null || echo "unknown")
    echo "       GPU: $GPU_NAME"
else
    warn "NeRF server not responding (needs GPU container running)"
fi

# ─── Test 6: Chat endpoint ───
echo ""
echo "Testing Chat endpoint..."
CHAT_RESPONSE=$(curl -s -X POST http://localhost:7071/api/chat \
    -H "Content-Type: application/json" \
    -d '{"message": "hello"}' 2>/dev/null || echo "")

if [ -n "$CHAT_RESPONSE" ]; then
    HAS_ERROR=$(echo "$CHAT_RESPONSE" | python3 -c "import sys,json; d=json.load(sys.stdin); print('error' in d)" 2>/dev/null || echo "True")
    if [ "$HAS_ERROR" = "False" ]; then
        pass "Chat endpoint responding"
    else
        warn "Chat endpoint returned error (check GEMINI_API_KEY in .env)"
    fi
else
    warn "Chat endpoint not responding"
fi

# ─── Summary ───
echo ""
echo "============================================================"
if [ $FAILED -eq 0 ]; then
    echo -e "  ${GREEN}All critical tests passed!${NC}"
else
    echo -e "  ${RED}$FAILED critical test(s) failed.${NC}"
fi
echo "============================================================"

exit $FAILED
