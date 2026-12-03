"""Start the local FastAPI service by itself."""

import argparse

from local_runtime import LOOPBACK_HOST, configure_local_runtime
from start_local import port_number


def main() -> None:
    parser = argparse.ArgumentParser(description="启动本机 FAQ 后端")
    parser.add_argument("--port", type=port_number, default=8000)
    args = parser.parse_args()
    configure_local_runtime()
    import uvicorn

    uvicorn.run("backend.main:app", host=LOOPBACK_HOST, port=args.port)


if __name__ == "__main__":
    main()
