# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""``python -m gpudrome``: serve the API on the configured host and port.

Running uvicorn by hand means repeating the bind address on a command line,
where it silently overrides the settings' loopback default.
"""

import uvicorn

from gpudrome.settings import Settings


def main() -> None:
    settings = Settings()
    uvicorn.run("gpudrome.app:app", host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
