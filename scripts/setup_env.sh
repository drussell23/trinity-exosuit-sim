#!/bin/bash

# Trinity Exosuit simulation - Environment Setup Script
# This script sets up the complete development environment

set -e  # Exit on any error

echo "🚀 Setting up Trinity Exosuit simulation Environment..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Python 3.8+ is installed
check_python() {
    print_status "Checking Python installation..."
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:2])))')
        print_success "Python $PYTHON_VERSION found"
    else
        print_error "Python 3.8+ is required but not installed"
        exit 1
    fi
}

# Check if pip is installed
check_pip() {
    print_status "Checking pip installation..."
    if command -v pip3 &> /dev/null; then
        print_success "pip3 found"
    else
        print_error "pip3 is required but not installed"
        exit 1
    fi
}

# Create virtual environment
create_venv() {
    print_status "Creating Python virtual environment..."
    if [ ! -d ".venv" ]; then
        "${PYTHON:-python3.12}" -m venv .venv   # 3.12: every pinned wheel exists for it
        print_success "Virtual environment created"
    else
        print_warning "Virtual environment already exists"
    fi
}

# Activate virtual environment
activate_venv() {
    print_status "Activating virtual environment..."
    source .venv/bin/activate
    print_success "Virtual environment activated"
}

# Install Python dependencies
install_python_deps() {
    print_status "Installing Python dependencies..."
    pip install --upgrade pip
    pip install -r requirements.txt
    print_success "Python dependencies installed"
}

# Install system dependencies (macOS)
install_system_deps_macos() {
    print_status "Installing system dependencies (macOS)..."
    if command -v brew &> /dev/null; then
        brew install cmake llvm protobuf
        print_success "System dependencies installed via Homebrew"
    else
        print_warning "Homebrew not found. Please install cmake, llvm and protobuf manually"
    fi
}

# Install system dependencies (Ubuntu/Debian)
install_system_deps_ubuntu() {
    print_status "Installing system dependencies (Ubuntu/Debian)..."
    sudo apt-get update
    sudo apt-get install -y build-essential cmake git
    print_success "System dependencies installed"
}

# Build the native safety limiter (the Python safety tests load it)
build_cpp_components() {
    print_status "Building the native safety limiter..."
    (cd native && cmake --preset release && cmake --build --preset release)
    print_success "Native safety limiter built"
}

# Run every test suite
run_tests() {
    print_status "Running tests..."
    for suite in backend/aerodynamics backend/safety backend/sim3d backend/stream backend/electrical scripts; do
        (cd "$suite" && python -m pytest -q)
    done
    (cd native && ctest --preset release --output-on-failure)
    print_success "Tests completed"
}

# Main setup function
main() {
    print_status "Starting Trinity Exosuit simulation setup..."
    
    # Check prerequisites
    check_python
    check_pip
    
    # Detect OS and install system dependencies
    if [[ "$OSTYPE" == "darwin"* ]]; then
        install_system_deps_macos
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        install_system_deps_ubuntu
    else
        print_warning "Unsupported OS. Please install cmake, gcc, and make manually"
    fi
    
    # Setup Python environment
    create_venv
    activate_venv
    install_python_deps
    
    # Build components
    build_cpp_components
    
    # Run tests
    run_tests
    
    print_success "🎉 Trinity Exosuit simulation environment setup complete!"
    print_status "To activate the environment, run: source .venv/bin/activate"
    print_status "To run a simulation: python scripts/start_simulation.py"
}

# Run main function
main "$@"


