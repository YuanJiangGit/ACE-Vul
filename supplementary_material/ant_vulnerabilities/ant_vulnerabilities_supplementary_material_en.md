# Issue Reports and Upstream Changes in ant

This supplement summarizes six findings in [theMackabu/ant](https://github.com/theMackabu/ant), their issue reports, and the corresponding maintainer responses and upstream changes. The two WebSocket findings are associated with Issue #478.

## 1. Use-after-free of RPC route name in error message formatting

**Issue:** [#475](https://github.com/theMackabu/ant/issues/475)

### Issue content

![](./fig/ant_issue_report_475.png)

In `src/modules/rpc.c`, the failure branch of `RpcServer.register()` frees the route name and then passes the same pointer to `js_mkerr()` for `%s` formatting. Constructing the error message therefore reads freed memory. The report triggers this branch by closing an RPC server and then attempting to register a route. The resulting error retains its expected prefix but contains a corrupted route name.

### Maintainer feedback and resolution

![](./fig/ant_fix_commit_8290f32.png)

The maintainer [replied](https://github.com/theMackabu/ant/issues/475#issuecomment-7225037773):

> I am removing ant:rpc, as its a legacy module that uses a half baked library

The issue was closed, and commit [`8290f32`](https://github.com/theMackabu/ant/commit/8290f32befa3bf9bd60f042acf076011af74a44b), **rpc: remove ant:rpc and the wirecall dependency**, subsequently removed the affected module. The change deleted the RPC implementation and associated headers, tests, and examples, and removed the wirecall dependency. Removing the module eliminated the affected registration path.

## 2. Incorrect payload limit check rejects valid control frames during fragmentation

**Issue:** [#478](https://github.com/theMackabu/ant/issues/478)

### Issue content

![](./fig/ant_issue_report_478_1.png)
![](./fig/ant_issue_report_478_2.png)

In `src/modules/websocket.c`, the server passes the remaining fragmented-message payload allowance to the parser in `src/http/websocket.c` before dispatching the frame by opcode. This applies the data-message budget to interleaved control frames. The report sets a 64-byte message limit, sends a non-final 63-byte text frame, and then sends a two-byte Ping. Although the Ping satisfies the control-frame length limit, the parser compares it against the remaining one-byte allowance and closes the connection with code 1009.

### Maintainer feedback and resolution

![](fig/ant_fix_commit_88ed89d.png)

Commit [`88ed89d`](https://github.com/theMackabu/ant/commit/88ed89d26afb017cf139d20973a9bb7d9d9762d8), **websocket, eventsource, streams: parse client frames in Ant, cap SSE events, fix Brotli state leak**, explicitly references `Fixes #478`. The change deducts the accumulated fragment length only when parsing continuation frames. Control frames interleaved with a fragmented message are consequently processed independently of its remaining payload allowance.

The accompanying [server-frame regression tests](https://github.com/theMackabu/ant/blob/88ed89d26afb017cf139d20973a9bb7d9d9762d8/tests/test_websocket_server_frames.cjs) cover a Ping between data fragments and verify that an oversized continuation still closes with code 1009. The issue was closed following the commit.

## 3. Improper validation accepts and ignores reserved WebSocket opcodes

**Related issue:** [#478](https://github.com/theMackabu/ant/issues/478), *Incorrect payload limit check rejects valid control frames during fragmentation*

### Issue content

![](./fig/ant_issue_report_478_1.png)
![](./fig/ant_issue_report_478_2.png)

The frame parser in `src/http/websocket.c` accepts reserved opcodes without checking that the opcode belongs to the supported WebSocket set. The server consumes these frames and silently discards them when no dispatch handler exists. In the reproduction, a frame with reserved opcode 3 is followed by a valid text frame. The server ignores the reserved frame and processes the subsequent text instead of terminating the connection with a protocol error.

### Maintainer feedback and resolution

![](fig/ant_fix_commit_88ed89d.png)

The same WebSocket commit, [`88ed89d`](https://github.com/theMackabu/ant/commit/88ed89d26afb017cf139d20973a9bb7d9d9762d8), explicitly treats reserved opcodes as protocol errors. It adds an opcode check to the shared parser, rejecting reserved values before frame processing.

The [server-frame tests](https://github.com/theMackabu/ant/blob/88ed89d26afb017cf139d20973a9bb7d9d9762d8/tests/test_websocket_server_frames.cjs) send a reserved-opcode frame followed by a valid message and check that an error occurs and the later message is not delivered. The [client-protocol tests](https://github.com/theMackabu/ant/blob/88ed89d26afb017cf139d20973a9bb7d9d9762d8/tests/test_websocket_client_protocol.cjs) also cover reserved opcodes.

## 4. Allocation of SSE line buffer without limits causes uncontrolled memory growth

**Issue:** [#477](https://github.com/theMackabu/ant/issues/477)

### Issue content

![](fig/ant_issue_report_477.png)

The Server-Sent Events parser in `src/http/eventsource.c` appends incoming bytes to a dynamically growing line buffer and resets the buffer only after receiving a newline. Without a line-length limit, a server can continuously send an unfinished line and cause sustained memory growth. In the reported reproduction, a server streams event data without newlines; the Ant client's resident memory increases from 9,371,648 to 73,269,248 bytes over five seconds.

### Maintainer feedback and resolution

![](fig/ant_fix_commit_88ed89d.png)

The commit [`88ed89d`](https://github.com/theMackabu/ant/commit/88ed89d26afb017cf139d20973a9bb7d9d9762d8) adds a `maxEventSize` option and explicitly references `Fixes #477`. The limit covers both the unfinished line and the pending event's accumulated data, with the maximum string length used as the default. The [HTTP protocol tests](https://github.com/theMackabu/ant/blob/88ed89d26afb017cf139d20973a9bb7d9d9762d8/tests/test_http_protocols.c) cover oversized unfinished lines, accumulated `data:` lines exceeding the event limit, and successful processing of successive events within the limit.

## 5. Missing release of unused zstate_t memory in Brotli stream constructors

**Issue:** [#476](https://github.com/theMackabu/ant/issues/476)

### Issue content

![](fig/ant_issue_report_476_1.png)
![](fig/ant_issue_report_476_2.png)

Both stream constructors in `src/streams/compression.c` allocate a `zstate_t` before checking the compression format. For Brotli, they create a separate `brotli_stream_state_t` and attach it to the stream with its own finalizer. The unused `zstate_t` is neither attached nor released, leaking memory on each construction. The report demonstrates the growth by creating 50,000 `CompressionStream('brotli')` objects, during which resident memory increases from 8.9 MiB to 582.6 MiB. The same allocation pattern affects `DecompressionStream`.

### Maintainer feedback and resolution

![](fig/ant_fix_commit_88ed89d.png)

Commit [`88ed89d`](https://github.com/theMackabu/ant/commit/88ed89d26afb017cf139d20973a9bb7d9d9762d8) explicitly references `Fixes #476` and changes both constructors. It initializes the `zstate_t` pointer to `NULL` and allocates the structure only inside the non-Brotli branch. Brotli construction therefore creates only the state managed by the Brotli finalizer. The issue was closed following this change.

## 6. Silver compiler crashes when bytecode buffer growth fails

**Issue:** [#472](https://github.com/theMackabu/ant/issues/472)

### Issue content

![](fig/ant_issue_report_472.png)

In `src/silver/compiler/emit.c`, the bytecode emitter assigns the result of `realloc()` directly to `c->code` and immediately writes the next byte without checking for allocation failure. When `realloc()` returns `NULL`, the write crashes the compiler. The report uses allocation-failure injection to trigger this path; UBSan and ASan identify a null-pointer offset and store before the process exits with `SIGSEGV`. Similar unchecked growth patterns occur in other compiler tables.

### Maintainer feedback and resolution

![](fig/ant_fix_commit_ad47f9d.png)

The maintainer first [replied](https://github.com/theMackabu/ant/issues/472#issuecomment-7170690079) "whoops" and later [identified the fix](https://github.com/theMackabu/ant/issues/472#issuecomment-7204347928):

> fixed by https://github.com/theMackabu/ant/commit/ad47f9d0f508f5dfb27e6ca4e0055346bd2cdc29

Commit [`ad47f9d`](https://github.com/theMackabu/ant/commit/ad47f9d0f508f5dfb27e6ca4e0055346bd2cdc29), **silver: recover from compiler allocation failures instead of writing through NULL**, introduces shared checked-growth and out-of-memory handling. It preserves the existing allocation on failure, records the compiler's failure state, and stops the affected write. The change also updates other compiler growth paths and adds [allocation-failure regression tests](https://github.com/theMackabu/ant/blob/ad47f9d0f508f5dfb27e6ca4e0055346bd2cdc29/tests/test_compiler_grow_oom.c). The issue was closed with the maintainer's fix reference.
