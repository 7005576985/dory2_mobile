import 'dart:async';
import 'dart:ffi';
import 'dart:isolate';

import 'package:ffi/ffi.dart';

typedef _DoryInitNative = Int32 Function(
  Pointer<Utf8> modelPath,
  Int32 numLoops,
  Int32 nThreads,
  Int32 nCtx,
);
typedef _DoryInitDart = int Function(
  Pointer<Utf8> modelPath,
  int numLoops,
  int nThreads,
  int nCtx,
);

typedef _TokenCallbackNative = Void Function(Pointer<Utf8> token, Bool isDone);

typedef _DoryGenerateStreamNative = Void Function(
  Pointer<Utf8> formattedPrompt,
  Pointer<NativeFunction<_TokenCallbackNative>> callback,
);
typedef _DoryGenerateStreamDart = void Function(
  Pointer<Utf8> formattedPrompt,
  Pointer<NativeFunction<_TokenCallbackNative>> callback,
);

typedef _DoryVoidNative = Void Function();
typedef _DoryVoidDart = void Function();

typedef _DoryGetRssNative = Int64 Function();
typedef _DoryGetRssDart = int Function();

class DoryTokenEvent {
  final String token;
  final bool isDone;
  final String? error;

  const DoryTokenEvent({
    required this.token,
    required this.isDone,
    this.error,
  });
}

// Top-level state for the background inference Isolate
SendPort? _bgStreamReplyPort;

void _onNativeToken(Pointer<Utf8> tokenPtr, bool isDone) {
  final port = _bgStreamReplyPort;
  if (port == null) return;
  final token = tokenPtr == nullptr ? '' : tokenPtr.toDartString();
  port.send({'token': token, 'isDone': isDone});
}

void _inferenceIsolateEntry(SendPort mainPort) {
  final commandPort = ReceivePort();
  mainPort.send(commandPort.sendPort);

  final lib = DynamicLibrary.open('libdory_bridge.so');

  final doryInit = lib.lookupFunction<_DoryInitNative, _DoryInitDart>('dory_init');
  final doryGenerateStream =
      lib.lookupFunction<_DoryGenerateStreamNative, _DoryGenerateStreamDart>(
    'dory_generate_stream',
  );
  final doryFree = lib.lookupFunction<_DoryVoidNative, _DoryVoidDart>('dory_free');

  final callbackPtr = Pointer.fromFunction<_TokenCallbackNative>(_onNativeToken);

  commandPort.listen((dynamic message) {
    if (message is! Map<String, dynamic>) return;
    final cmd = message['cmd'] as String?;

    if (cmd == 'init') {
      final replyPort = message['replyPort'] as SendPort;
      final modelPath = message['modelPath'] as String;
      final numLoops = message['numLoops'] as int;
      final nThreads = message['nThreads'] as int;
      final nCtx = message['nCtx'] as int;

      final pathPtr = modelPath.toNativeUtf8();
      try {
        final rc = doryInit(pathPtr, numLoops, nThreads, nCtx);
        replyPort.send(rc);
      } finally {
        calloc.free(pathPtr);
      }
    } else if (cmd == 'generate') {
      final streamPort = message['streamPort'] as SendPort;
      final prompt = message['prompt'] as String;
      _bgStreamReplyPort = streamPort;

      final promptPtr = prompt.toNativeUtf8();
      try {
        doryGenerateStream(promptPtr, callbackPtr);
      } catch (e) {
        streamPort.send({'token': '', 'isDone': true, 'error': e.toString()});
      } finally {
        calloc.free(promptPtr);
        _bgStreamReplyPort = null;
      }
    } else if (cmd == 'free') {
      final replyPort = message['replyPort'] as SendPort;
      doryFree();
      replyPort.send(true);
    } else if (cmd == 'shutdown') {
      doryFree();
      commandPort.close();
    }
  });
}

class DoryEngine {
  Isolate? _isolate;
  SendPort? _bgCommandPort;
  DynamicLibrary? _uiLib;
  _DoryVoidDart? _uiStopFn;
  _DoryGetRssDart? _uiGetRssFn;

  bool _isInitialized = false;
  bool get isInitialized => _isInitialized;

  Future<void> _ensureIsolate() async {
    if (_isolate != null && _bgCommandPort != null) return;

    final readyPort = ReceivePort();
    _isolate = await Isolate.spawn(
      _inferenceIsolateEntry,
      readyPort.sendPort,
      debugName: 'DoryInferenceIsolate',
    );
    _bgCommandPort = await readyPort.first as SendPort;
    readyPort.close();

    // Bind lock-free / atomic-safe functions on UI isolate for instant stop & telemetry
    _uiLib ??= DynamicLibrary.open('libdory_bridge.so');
    _uiStopFn ??= _uiLib!.lookupFunction<_DoryVoidNative, _DoryVoidDart>('dory_stop');
    _uiGetRssFn ??=
        _uiLib!.lookupFunction<_DoryGetRssNative, _DoryGetRssDart>('dory_get_rss_bytes');
  }

  Future<int> initModel({
    required String modelPath,
    int numLoops = 2,
    int nThreads = 2,
    int nCtx = 4096,
  }) async {
    await _ensureIsolate();
    final replyPort = ReceivePort();
    _bgCommandPort!.send({
      'cmd': 'init',
      'modelPath': modelPath,
      'numLoops': numLoops,
      'nThreads': nThreads,
      'nCtx': nCtx,
      'replyPort': replyPort.sendPort,
    });
    final rc = await replyPort.first as int;
    replyPort.close();
    _isInitialized = (rc == 0);
    return rc;
  }

  Stream<DoryTokenEvent> generateStream(String prompt) async* {
    if (!_isInitialized || _bgCommandPort == null) {
      yield const DoryTokenEvent(
        token: '',
        isDone: true,
        error: 'Model is not loaded.',
      );
      return;
    }

    final streamPort = ReceivePort();
    _bgCommandPort!.send({
      'cmd': 'generate',
      'prompt': prompt,
      'streamPort': streamPort.sendPort,
    });

    await for (final dynamic msg in streamPort) {
      if (msg is Map) {
        final token = (msg['token'] as String?) ?? '';
        final isDone = (msg['isDone'] as bool?) ?? false;
        final error = msg['error'] as String?;
        yield DoryTokenEvent(token: token, isDone: isDone, error: error);
        if (isDone) {
          streamPort.close();
          break;
        }
      }
    }
  }

  void stopGeneration() {
    _uiStopFn?.call();
  }

  double getRssMb() {
    final fn = _uiGetRssFn;
    if (fn == null) return 0.0;
    final bytes = fn();
    if (bytes <= 0) return 0.0;
    return bytes / (1024.0 * 1024.0);
  }

  Future<void> freeModel() async {
    _isInitialized = false;
    if (_bgCommandPort == null) return;
    final replyPort = ReceivePort();
    _bgCommandPort!.send({
      'cmd': 'free',
      'replyPort': replyPort.sendPort,
    });
    await replyPort.first;
    replyPort.close();
  }

  Future<void> dispose() async {
    _isInitialized = false;
    _bgCommandPort?.send({'cmd': 'shutdown'});
    _isolate?.kill(priority: Isolate.beforeNextEvent);
    _isolate = null;
    _bgCommandPort = null;
  }
}
