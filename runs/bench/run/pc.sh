#!/bin/sh
# Run a PowerShell script from stdin on the PC.
exec ssh -T -o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes ${PC_OPTIONS?} mypc 'pwsh -NoProfile -Command -'
