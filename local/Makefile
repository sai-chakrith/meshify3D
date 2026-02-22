# ============================================================
# meshify3D Local Development — Makefile
# Usage: cd local && make help
# ============================================================

.PHONY: help setup up down restart logs build clean test \
        up-functions up-nerf train gpu-check

COMPOSE = docker compose

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

# ─── Setup ───────────────────────────────────────────────

setup: ## First-time setup (create .env, dirs, check deps)
	@chmod +x scripts/*.sh
	@bash scripts/setup.sh

# ─── Docker Compose ──────────────────────────────────────

build: ## Build all Docker images
	$(COMPOSE) build

up: ## Start all services (functions + azurite + nerf)
	$(COMPOSE) up -d
	@echo ""
	@echo "  Functions: http://localhost:7071/api/"
	@echo "  NeRF:      http://localhost:8765/health"
	@echo ""

up-functions: ## Start only Azure Functions + Azurite (no GPU needed)
	$(COMPOSE) up -d functions azurite
	@echo ""
	@echo "  Functions: http://localhost:7071/api/"
	@echo ""

up-nerf: ## Start only NeRF server (needs GPU)
	$(COMPOSE) up -d nerf
	@echo ""
	@echo "  NeRF: http://localhost:8765/health"
	@echo ""

down: ## Stop all services
	$(COMPOSE) down

restart: ## Restart all services
	$(COMPOSE) restart

logs: ## Follow logs for all services
	$(COMPOSE) logs -f

logs-functions: ## Follow Azure Functions logs
	$(COMPOSE) logs -f functions

logs-nerf: ## Follow NeRF server logs
	$(COMPOSE) logs -f nerf

# ─── NeRF Training ───────────────────────────────────────

train: ## Train NeRF (usage: make train MESH=/data/meshes/spine.ply METHOD=nerfacto)
	$(COMPOSE) run --rm nerf python -m nerf train \
		--mesh $(MESH) \
		--method $(or $(METHOD),nerfacto) \
		--output /data/nerf_output

gpu-check: ## Check GPU compatibility inside container
	$(COMPOSE) run --rm nerf python -m nerf gpu-check

render: ## Render orbit video (usage: make render MODEL=/data/nerf_output/.../step-30000.ckpt)
	$(COMPOSE) run --rm nerf python -m nerf render \
		--model $(MODEL) \
		--output /data/nerf_output \
		--mode orbit

export-mesh: ## Export mesh from trained model (usage: make export-mesh MODEL=...)
	$(COMPOSE) run --rm nerf python -m nerf export \
		--model $(MODEL) \
		--output /data/nerf_output \
		--format mesh

# ─── Testing ─────────────────────────────────────────────

test: ## Run local stack tests
	@chmod +x scripts/test.sh
	@bash scripts/test.sh

# ─── Cleanup ─────────────────────────────────────────────

clean: ## Stop services and remove volumes
	$(COMPOSE) down -v --remove-orphans
	@echo "Volumes and containers removed."

clean-images: ## Remove built Docker images
	$(COMPOSE) down --rmi local -v --remove-orphans
	@echo "Images, volumes, and containers removed."
