# SPDX-FileCopyrightText: 2026 Chytrá Bedna s.r.o.
# SPDX-License-Identifier: Apache-2.0
"""The GPU dispatcher. Today: the **request lane** (requirements
§4.8) — admission order for short OpenAI-compatible calls to the resident
llama.cpp. The job lane, leases and swap windows are not here yet.

The HTTP side lives in ``gpudrome.proxy``; this package holds what can be
tested without a socket: config, the pure scheduler, metrics, the ledger.
"""
