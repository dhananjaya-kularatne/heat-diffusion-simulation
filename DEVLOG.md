# Development Log

## 2026-11-11 - Repository setup and serial baseline

**Work completed:** Set up the issued course repository and student details. Derived Domain 1 from the rightmost digit of IT24103431. Developed the proposed 2-D heat-diffusion baseline and reference tests with AI assistance, and prepared PROPOSAL.md. The input-cell count is preserved through an integer-factor rectangular grid layout.

**Verification:** The original serial skeleton compiled and produced checksum 49775.842925 for n=1024. The replacement 2-D baseline compiled without warnings and produced checksum 30791.036858 for n=1024 and 9589310.345386 for n=200000. All four reference-test groups passed, including full-grid comparisons, boundary preservation, iteration parity, initialization and invalid inputs. The student independently rebuilt and ran the n=1024 case and all four test groups, then reviewed the proposal after pushing the baseline milestone.

**Environment:** Ubuntu 24.04.3 LTS under WSL 2; GCC 13.3.0; GNU Make 4.3. Compiler tools were available inside Ubuntu despite being absent from the Windows PowerShell PATH.

**Issues encountered:** Bash line-continuation syntax caused Git staging errors when used in PowerShell. Separate PowerShell commands resolved the issue. The Makefile and benchmark script use different default sizes, so the evaluation workload needs coordinator confirmation.

**Project status:** Algorithm approval, benchmark-size confirmation and parallel implementation are outstanding. Full performance measurements have not yet been collected.

**Proposal submission:** The student confirmed sending the proposal email to nuwan.k@sliit.lk on 11 November 2026, requesting algorithm approval and benchmark-size confirmation. A response has not yet been received.

## 2026-11-14 - Approval confirmation

**Approval:** The student confirmed receiving the lecturer's reply, "APPROVE". The algorithm is approved. The reply did not explicitly state a benchmark size; n=4000000 and 100 steps remain the proposed evaluation workload.

**Verification:** Re-ran python3 tests/test_serial.py before making further code changes; all four test groups passed.
