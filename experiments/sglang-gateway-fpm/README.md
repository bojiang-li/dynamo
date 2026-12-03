# SGLang gateway metrics through Dynamo's planner

Measured on a DGX Spark, 3 December 2026, for [Dynamo #19564](https://github.com/ai-dynamo/dynamo/issues/19564). Four concurrent real generations exposed two independent failures in the multi-gateway metrics path. The SGLang scheduler emits its parent's worker ID. Rewriting that ID at each gateway makes discovery work, then the stock planner sees two workers for one configured decoder replica. [The proposed planner change](https://github.com/bojiang-li/dynamo/commit/b02fadf997374051d1d292a1ef535da08f653c3a) counts the scheduler once per engine and data-parallel rank.

| Deployment | Stock planner | Experimental planner |
| --- | --- | --- |
| Stock single gateway, one scheduler | One row, advises growing from one replica to two | Same decision |
| Two gateways with only the production guard bypassed | No matched rows, one unregistered parent ID, two missing ranks | Same join failure |
| Two gateways with experimental per-gateway identity rewriting | Two rows for one physical scheduler, scaling skipped | One row, advises growing from one replica to two |
| Two gateways on one scheduler plus a separate single-gateway scheduler | Three rows for two schedulers, scaling skipped | Two rows, advises growing from two replicas to three |

The unmodified CLI rejected the multi-gateway metrics configuration as expected. All three serving configurations above involving a single scheduler completed four requests of 256 input and 96 output tokens each. On the shared engine both gateways reported the same scheduler step 104 with four decode requests and 1,404 scheduled decode KV tokens. In the two-scheduler trial, 680 output tokens completed. The two physical schedulers had three and one decode requests, respectively, with 1,431 and 519 scheduled decode KV tokens. These were independent SGLang scheduler processes sharing one physical GPU.

## Routing, delivery, and restart

A separate unpinned native Rust KV router request returned 160 output tokens. The response named one of the registered gateways for both prefill and decode. Subscribers at the physical scheduler socket and both gateway sockets captured 159 common active counters. Every field except the worker ID matched across all three streams. Both gateways could subscribe to the same underlying SGLang PUB socket in this version.

A native Dynamo client and metrics subscriber remained alive while one gateway received SIGTERM. The parent exited with status 1 and shut down its sibling. From the observer start, the old endpoints, cards and samples had disappeared at 14.31 seconds. At 45.76 seconds both new endpoint IDs had healthy samples. Each new endpoint then produced eight tokens. Restarting under the same hostname reused the engine's hostname and parent PID label in this trial.

## Environment and scope

Dynamo Python package and native runtime were both `1.8.0.dev20261202`, SGLang was `0.5.23`, and Torch was `2.14.1+cu130`. The workers used the pinned NVIDIA SGLang runtime image and local Qwen3-0.6B weights in bfloat16. All measured requests and forward-pass samples came from inference. Dynamo used file discovery, TCP requests and ZMQ events. The stock nightly planner provider matched upstream `6c9b7872872a` byte for byte.

The experimental per-gateway Python bridge subscribed to the original SGLang socket, decoded MessagePack, replaced only `worker_id` with the gateway connection ID, and fed the result to the unmodified native Dynamo relay. The planner compared both implementations on the same native subscriber snapshot. An independent live candidate subscriber also verified the row count. The application configured one or two decoder replicas for each trial and 2,304 KV tokens of capacity per scheduler. The test used a 10% scale-up threshold and a 5% scale-down threshold to exercise the production decision method. The experiment recorded planner advice without actuating a Kubernetes deployment. The results cover data-parallel rank zero and the ZMQ event backend.

The aggregate measurements and version hashes are in [results.json](results.json). Run `python3 check_evidence.py` in this directory to validate the recorded identities, counts, decisions and recovery transitions.
