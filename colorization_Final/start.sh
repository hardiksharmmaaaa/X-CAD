#!/bin/bash
# X-CAD Threat Colorization - Startup Script

set -e
cd "$(dirname "$0")"

echo "🚀 Starting X-CAD Threat Colorization System"
echo "=============================================="

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if we're in the right directory
if [ ! -f "docker-compose.yml" ]; then
    echo -e "${RED}Error: docker-compose.yml not found. Please run from project root.${NC}"
    exit 1
fi

# Function to check if a command exists
command_exists() {
    command -v "$1" >/dev/null 2>&1
}

# Check prerequisites
echo -e "${BLUE}Checking prerequisites...${NC}"

if ! command_exists docker; then
    echo -e "${RED}Docker is not installed. Please install Docker first.${NC}"
    exit 1
fi

if ! command_exists docker-compose && ! docker compose version >/dev/null 2>&1; then
    echo -e "${RED}Docker Compose is not installed. Please install Docker Compose first.${NC}"
    exit 1
fi

# Use docker compose or docker-compose
DOCKER_COMPOSE="docker compose"
if ! docker compose version >/dev/null 2>&1; then
    DOCKER_COMPOSE="docker-compose"
fi

echo -e "${GREEN}Prerequisites check passed!${NC}"

# Check for NVIDIA GPU support
if command_exists nvidia-smi; then
    echo -e "${GREEN}NVIDIA GPU detected. Add docker-compose.gpu.yml to enable container GPU access.${NC}"
else
    echo -e "${YELLOW}No NVIDIA GPU detected. Running in CPU mode.${NC}"
fi

# Build and start services
echo -e "${BLUE}Building and starting services...${NC}"

$DOCKER_COMPOSE up --build -d

# Wait for services to be healthy
echo -e "${BLUE}Waiting for services to be ready...${NC}"

# Wait for backend
for i in {1..30}; do
    if curl -fsS http://localhost:8000/health >/dev/null 2>&1; then
        echo -e "${GREEN}Backend is ready!${NC}"
        break
    fi
    if [ $i -eq 30 ]; then
        echo -e "${RED}Backend failed to start. Check logs with: $DOCKER_COMPOSE logs backend${NC}"
        exit 1
    fi
    sleep 2
done

# Wait for frontend
for i in {1..30}; do
    if curl -fsS http://localhost:3000 >/dev/null 2>&1; then
        echo -e "${GREEN}Frontend is ready!${NC}"
        break
    fi
    if [ $i -eq 30 ]; then
        echo -e "${RED}Frontend failed to start. Check logs with: $DOCKER_COMPOSE logs frontend${NC}"
        exit 1
    fi
    sleep 2
done

echo ""
echo -e "${GREEN}=============================================="
echo -e "✅ X-CAD Threat Colorization is running!"
echo -e "==============================================${NC}"
echo ""
echo -e "${BLUE}Frontend:${NC} http://localhost:3000"
echo -e "${BLUE}Backend API:${NC} http://localhost:8000"
echo -e "${BLUE}API Docs:${NC} http://localhost:8000/docs"
echo ""
echo -e "${YELLOW}Commands:${NC}"
echo -e "  View logs:     $DOCKER_COMPOSE logs -f"
echo -e "  Stop:          $DOCKER_COMPOSE down"
echo -e "  Restart:       $DOCKER_COMPOSE restart"
echo -e "  Rebuild:       $DOCKER_COMPOSE up --build -d"
echo ""