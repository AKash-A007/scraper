.PHONY: install test validate run stats up down logs monitor
install:  ; pip install -r requirements.txt -r requirements-ml.txt -r requirements-dev.txt
test:     ; python -m pytest -q tests
validate: ; python -m ytfp.main validate
run:      ; python -m ytfp.main run
stats:    ; python -m ytfp.main stats
up:       ; docker compose up -d --build
monitor:  ; docker compose --profile monitoring --profile labelstudio up -d --build
down:     ; docker compose down
logs:     ; docker compose logs -f pipeline
