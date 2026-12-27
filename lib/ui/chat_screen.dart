import 'dart:async';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter_markdown/flutter_markdown.dart';

import '../ffi/dory_ffi.dart';

class ChatMessage {
  final String id;
  final bool isUser;
  String rawText;
  final DateTime timestamp;

  ChatMessage({
    required this.id,
    required this.isUser,
    required this.rawText,
    DateTime? timestamp,
  }) : timestamp = timestamp ?? DateTime.now();
}

class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  final DoryEngine _engine = DoryEngine();
  final TextEditingController _inputController = TextEditingController();
  final ScrollController _scrollController = ScrollController();
  final List<ChatMessage> _messages = [];

  String? _modelPath;
  String _modelName = 'No model loaded';
  int _numLoops = 2;
  bool _isLoadingModel = false;
  bool _isGenerating = false;
  double _tokensPerSec = 0.0;
  double _ramMb = 0.0;

  Timer? _telemetryTimer;
  StreamSubscription<DoryTokenEvent>? _genSub;

  @override
  void initState() {
    super.initState();
    _telemetryTimer = Timer.periodic(const Duration(seconds: 2), (_) {
      if (!mounted) return;
      final rss = _engine.getRssMb();
      if (rss > 0) {
        setState(() => _ramMb = rss);
      }
    });
  }

  @override
  void dispose() {
    _telemetryTimer?.cancel();
    _genSub?.cancel();
    _inputController.dispose();
    _scrollController.dispose();
    _engine.dispose();
    super.dispose();
  }

  Future<void> _pickAndLoadModel() async {
    if (_isGenerating || _isLoadingModel) return;

    final result = await FilePicker.platform.pickFiles(
      type: FileType.any,
      allowMultiple: false,
      withData: false,
      withReadStream: false,
    );

    if (result == null || result.files.isEmpty) return;
    final path = result.files.single.path;
    if (path == null || path.isEmpty) {
      _showSnack('Unable to resolve file path. Place .gguf in /sdcard/Download/.');
      return;
    }

    if (!path.toLowerCase().endsWith('.gguf')) {
      _showSnack('Please select a valid .gguf model file.');
      return;
    }

    await _loadModel(path, _numLoops);
  }

  Future<void> _loadModel(String path, int loops) async {
    setState(() {
      _isLoadingModel = true;
      _modelPath = path;
      _modelName = path.split(Platform.pathSeparator).last;
    });

    final rc = await _engine.initModel(
      modelPath: path,
      numLoops: loops,
      nThreads: 2,
      nCtx: 4096,
    );

    if (!mounted) return;
    setState(() {
      _isLoadingModel = false;
      _ramMb = _engine.getRssMb();
    });

    if (rc != 0) {
      _showSnack('Failed to load model (error $rc). Check RAM & storage permissions.');
    } else {
      _showSnack('Loaded $_modelName with ${loops}x thinking loops.');
    }
  }

  Future<void> _onLoopChanged(int newLoops) async {
    if (newLoops == _numLoops) return;
    setState(() => _numLoops = newLoops);

    if (_modelPath != null && !_isGenerating) {
      await _engine.freeModel();
      await _loadModel(_modelPath!, newLoops);
    }
  }

  Future<void> _sendMessage() async {
    final text = _inputController.text.trim();
    if (text.isEmpty || _isGenerating || _isLoadingModel) return;

    if (!_engine.isInitialized) {
      _showSnack('Load a Dory 2.0 .gguf model first.');
      return;
    }

    _inputController.clear();
    final userMsg = ChatMessage(
      id: '${DateTime.now().microsecondsSinceEpoch}_u',
      isUser: true,
      rawText: text,
    );
    final assistantMsg = ChatMessage(
      id: '${DateTime.now().microsecondsSinceEpoch}_a',
      isUser: false,
      rawText: '',
    );

    setState(() {
      _messages.add(userMsg);
      _messages.add(assistantMsg);
      _isGenerating = true;
      _tokensPerSec = 0.0;
    });
    _scrollToBottom();

    int tokenCount = 0;
    final sw = Stopwatch()..start();

    _genSub = _engine.generateStream(text).listen(
      (event) {
        if (!mounted) return;
        if (event.error != null) {
          _showSnack('Generation error: ${event.error}');
        }
        if (event.token.isNotEmpty) {
          tokenCount++;
          final elapsedSec = sw.elapsedMilliseconds / 1000.0;
          setState(() {
            assistantMsg.rawText += event.token;
            if (elapsedSec > 0.1) {
              _tokensPerSec = tokenCount / elapsedSec;
            }
          });
          _scrollToBottom();
        }
        if (event.isDone) {
          sw.stop();
          setState(() {
            _isGenerating = false;
            _ramMb = _engine.getRssMb();
          });
        }
      },
      onError: (Object e) {
        if (!mounted) return;
        setState(() => _isGenerating = false);
        _showSnack('Stream error: $e');
      },
    );
  }

  void _stopGeneration() {
    _engine.stopGeneration();
  }

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!_scrollController.hasClients) return;
      _scrollController.animateTo(
        _scrollController.position.maxScrollExtent,
        duration: const Duration(milliseconds: 180),
        curve: Curves.easeOut,
      );
    });
  }

  void _showSnack(String message) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(message),
        behavior: SnackBarBehavior.floating,
      ),
    );
  }

  String _formatRam(double mb) {
    if (mb <= 0) return '-- MB';
    if (mb >= 1024) return '${(mb / 1024.0).toStringAsFixed(2)} GB';
    return '${mb.toStringAsFixed(0)} MB';
  }

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;

    return Scaffold(
      appBar: AppBar(
        titleSpacing: 16,
        title: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text(
              'Dory 2.0',
              style: TextStyle(fontWeight: FontWeight.w700, fontSize: 18),
            ),
            Text(
              _isLoadingModel ? 'Loading model...' : _modelName,
              maxLines: 1,
              overflow: TextOverflow.ellipsis,
              style: TextStyle(fontSize: 11, color: cs.onSurfaceVariant),
            ),
          ],
        ),
        actions: [
          Container(
            margin: const EdgeInsets.symmetric(vertical: 10),
            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
            decoration: BoxDecoration(
              color: cs.surfaceContainerHighest.withValues(alpha: 0.7),
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.4)),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Icon(Icons.speed_rounded, size: 14, color: cs.primary),
                const SizedBox(width: 4),
                Text(
                  '${_tokensPerSec.toStringAsFixed(1)} t/s',
                  style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600),
                ),
                const SizedBox(width: 8),
                Icon(Icons.memory_rounded, size: 14, color: cs.secondary),
                const SizedBox(width: 4),
                Text(
                  _formatRam(_ramMb),
                  style: const TextStyle(fontSize: 11, fontWeight: FontWeight.w600),
                ),
              ],
            ),
          ),
          IconButton(
            tooltip: 'Select .gguf Model',
            onPressed: (_isGenerating || _isLoadingModel) ? null : _pickAndLoadModel,
            icon: _isLoadingModel
                ? const SizedBox(
                    width: 18,
                    height: 18,
                    child: CircularProgressIndicator(strokeWidth: 2),
                  )
                : const Icon(Icons.folder_open_rounded),
          ),
        ],
        bottom: PreferredSize(
          preferredSize: const Size.fromHeight(48),
          child: Container(
            padding: const EdgeInsets.fromLTRB(16, 0, 16, 8),
            child: Row(
              children: [
                Icon(Icons.loop_rounded, size: 16, color: cs.primary),
                const SizedBox(width: 8),
                Text(
                  'Thinking Loops: ${_numLoops}x',
                  style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600),
                ),
                Expanded(
                  child: SliderTheme(
                    data: SliderTheme.of(context).copyWith(
                      trackHeight: 3,
                      thumbShape: const RoundSliderThumbShape(enabledThumbRadius: 7),
                    ),
                    child: Slider(
                      value: _numLoops.toDouble(),
                      min: 1,
                      max: 4,
                      divisions: 3,
                      label: '${_numLoops}x',
                      onChanged: (_isGenerating || _isLoadingModel)
                          ? null
                          : (val) => setState(() => _numLoops = val.round()),
                      onChangeEnd: (_isGenerating || _isLoadingModel)
                          ? null
                          : (val) => _onLoopChanged(val.round()),
                    ),
                  ),
                ),
                Text(
                  _loopLabel(_numLoops),
                  style: TextStyle(fontSize: 11, color: cs.onSurfaceVariant),
                ),
              ],
            ),
          ),
        ),
      ),
      body: Column(
        children: [
          Expanded(
            child: _messages.isEmpty ? _buildEmptyState(cs) : _buildMessageList(),
          ),
          _buildInputBar(cs),
        ],
      ),
    );
  }

  String _loopLabel(int loops) {
    switch (loops) {
      case 1:
        return 'Fast';
      case 2:
        return 'Balanced';
      case 3:
        return 'Thor.';
      case 4:
        return 'Deep';
      default:
        return '';
    }
  }

  Widget _buildEmptyState(ColorScheme cs) {
    return Center(
      child: Padding(
        padding: const EdgeInsets.all(28),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Container(
              padding: const EdgeInsets.all(18),
              decoration: BoxDecoration(
                color: cs.primaryContainer.withValues(alpha: 0.25),
                shape: BoxShape.circle,
              ),
              child: Icon(Icons.auto_awesome_rounded, size: 36, color: cs.primary),
            ),
            const SizedBox(height: 16),
            const Text(
              'NVIDIA Dory 2.0 (4B) Offline',
              style: TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
            ),
            const SizedBox(height: 8),
            Text(
              _engine.isInitialized
                  ? 'Model ready (${_numLoops}x loops). Ask anything.'
                  : 'Tap the folder icon to load a quantized Dory 2.0 .gguf model directly from /sdcard/Download/.',
              textAlign: TextAlign.center,
              style: TextStyle(fontSize: 13, color: cs.onSurfaceVariant),
            ),
            if (!_engine.isInitialized) ...[
              const SizedBox(height: 18),
              FilledButton.icon(
                onPressed: _isLoadingModel ? null : _pickAndLoadModel,
                icon: const Icon(Icons.folder_open_rounded, size: 18),
                label: const Text('Load .gguf Model'),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _buildMessageList() {
    return ListView.builder(
      controller: _scrollController,
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 12),
      itemCount: _messages.length,
      itemBuilder: (context, index) {
        final msg = _messages[index];
        final isLastStreaming = _isGenerating && index == _messages.length - 1;
        return _MessageBubble(
          message: msg,
          isStreaming: isLastStreaming,
        );
      },
    );
  }

  Widget _buildInputBar(ColorScheme cs) {
    return SafeArea(
      top: false,
      child: Container(
        padding: const EdgeInsets.fromLTRB(12, 8, 12, 12),
        decoration: BoxDecoration(
          color: cs.surface,
          border: Border(
            top: BorderSide(color: cs.outlineVariant.withValues(alpha: 0.3)),
          ),
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.end,
          children: [
            Expanded(
              child: TextField(
                controller: _inputController,
                minLines: 1,
                maxLines: 5,
                textInputAction: TextInputAction.send,
                onSubmitted: (_) => _sendMessage(),
                decoration: InputDecoration(
                  hintText: _engine.isInitialized
                      ? 'Message Dory 2.0 (${_numLoops}x)...'
                      : 'Load a .gguf model to chat...',
                  filled: true,
                  fillColor: cs.surfaceContainerHighest.withValues(alpha: 0.55),
                  contentPadding: const EdgeInsets.symmetric(
                    horizontal: 16,
                    vertical: 12,
                  ),
                  border: OutlineInputBorder(
                    borderRadius: BorderRadius.circular(24),
                    borderSide: BorderSide.none,
                  ),
                ),
              ),
            ),
            const SizedBox(width: 8),
            AnimatedSwitcher(
              duration: const Duration(milliseconds: 180),
              child: _isGenerating
                  ? IconButton.filled(
                      key: const ValueKey('stop'),
                      onPressed: _stopGeneration,
                      style: IconButton.styleFrom(
                        backgroundColor: cs.errorContainer,
                        foregroundColor: cs.onErrorContainer,
                      ),
                      icon: const Icon(Icons.stop_rounded),
                    )
                  : IconButton.filled(
                      key: const ValueKey('send'),
                      onPressed: _sendMessage,
                      icon: const Icon(Icons.arrow_upward_rounded),
                    ),
            ),
          ],
        ),
      ),
    );
  }
}

class _MessageBubble extends StatefulWidget {
  final ChatMessage message;
  final bool isStreaming;

  const _MessageBubble({
    required this.message,
    required this.isStreaming,
  });

  @override
  State<_MessageBubble> createState() => _MessageBubbleState();
}

class _MessageBubbleState extends State<_MessageBubble> {
  bool _thinkExpanded = false;

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;
    if (widget.message.isUser) {
      return Align(
        alignment: Alignment.centerRight,
        child: Container(
          margin: const EdgeInsets.only(left: 52, bottom: 12),
          padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 11),
          decoration: BoxDecoration(
            color: cs.primaryContainer,
            borderRadius: const BorderRadius.only(
              topLeft: Radius.circular(18),
              topRight: Radius.circular(18),
              bottomLeft: Radius.circular(18),
              bottomRight: Radius.circular(4),
            ),
          ),
          child: Text(
            widget.message.rawText,
            style: TextStyle(color: cs.onPrimaryContainer, fontSize: 14.5),
          ),
        ),
      );
    }

    final parsed = _parseThinkBlocks(widget.message.rawText);

    return Align(
      alignment: Alignment.centerLeft,
      child: Container(
        margin: const EdgeInsets.only(right: 24, bottom: 16),
        padding: const EdgeInsets.all(14),
        decoration: BoxDecoration(
          color: cs.surfaceContainerLow,
          borderRadius: BorderRadius.circular(16),
          border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.3)),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            if (parsed.thinking.isNotEmpty) ...[
              _ThinkingCard(
                thinkingText: parsed.thinking,
                isThinkingActive: widget.isStreaming && !parsed.thinkClosed,
                expanded: _thinkExpanded,
                onToggle: () => setState(() => _thinkExpanded = !_thinkExpanded),
              ),
              if (parsed.answer.isNotEmpty) const SizedBox(height: 10),
            ],
            if (parsed.answer.isNotEmpty)
              MarkdownBody(
                data: parsed.answer,
                selectable: true,
                styleSheet: MarkdownStyleSheet.fromTheme(Theme.of(context)).copyWith(
                  p: const TextStyle(fontSize: 14.5, height: 1.45),
                  code: TextStyle(
                    fontFamily: 'monospace',
                    fontSize: 13,
                    backgroundColor: cs.surfaceContainerHighest,
                  ),
                  codeblockDecoration: BoxDecoration(
                    color: const Color(0xFF0A0D12),
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.3)),
                  ),
                ),
              )
            else if (widget.isStreaming && parsed.thinking.isEmpty)
              Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  SizedBox(
                    width: 14,
                    height: 14,
                    child: CircularProgressIndicator(
                      strokeWidth: 2,
                      color: cs.primary,
                    ),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    'Running looped pass...',
                    style: TextStyle(fontSize: 12, color: cs.onSurfaceVariant),
                  ),
                ],
              ),
          ],
        ),
      ),
    );
  }

  _ParsedResponse _parseThinkBlocks(String raw) {
    const openTag = '<think>';
    const closeTag = '</think>';

    final openIdx = raw.indexOf(openTag);
    if (openIdx == -1) {
      return _ParsedResponse(thinking: '', answer: raw.trim(), thinkClosed: true);
    }

    final afterOpen = openIdx + openTag.length;
    final closeIdx = raw.indexOf(closeTag, afterOpen);
    if (closeIdx == -1) {
      return _ParsedResponse(
        thinking: raw.substring(afterOpen).trim(),
        answer: '',
        thinkClosed: false,
      );
    }

    final thinking = raw.substring(afterOpen, closeIdx).trim();
    final answer = raw.substring(closeIdx + closeTag.length).trim();
    return _ParsedResponse(thinking: thinking, answer: answer, thinkClosed: true);
  }
}

class _ParsedResponse {
  final String thinking;
  final String answer;
  final bool thinkClosed;

  const _ParsedResponse({
    required this.thinking,
    required this.answer,
    required this.thinkClosed,
  });
}

class _ThinkingCard extends StatelessWidget {
  final String thinkingText;
  final bool isThinkingActive;
  final bool expanded;
  final VoidCallback onToggle;

  const _ThinkingCard({
    required this.thinkingText,
    required this.isThinkingActive,
    required this.expanded,
    required this.onToggle,
  });

  @override
  Widget build(BuildContext context) {
    final cs = Theme.of(context).colorScheme;

    return Container(
      decoration: BoxDecoration(
        color: cs.surfaceContainerHighest.withValues(alpha: 0.45),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: cs.outlineVariant.withValues(alpha: 0.35)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          InkWell(
            onTap: onToggle,
            borderRadius: BorderRadius.circular(12),
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
              child: Row(
                children: [
                  if (isThinkingActive)
                    SizedBox(
                      width: 13,
                      height: 13,
                      child: CircularProgressIndicator(
                        strokeWidth: 2,
                        color: cs.primary,
                      ),
                    )
                  else
                    Icon(Icons.psychology_rounded, size: 16, color: cs.primary),
                  const SizedBox(width: 8),
                  Expanded(
                    child: Text(
                      isThinkingActive ? 'Thinking...' : 'Reasoning Process',
                      style: TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.w600,
                        color: cs.onSurfaceVariant,
                      ),
                    ),
                  ),
                  Icon(
                    expanded ? Icons.expand_less_rounded : Icons.expand_more_rounded,
                    size: 18,
                    color: cs.onSurfaceVariant,
                  ),
                ],
              ),
            ),
          ),
          AnimatedCrossFade(
            firstChild: const SizedBox.shrink(),
            secondChild: Padding(
              padding: const EdgeInsets.fromLTRB(12, 0, 12, 10),
              child: SelectableText(
                thinkingText,
                style: TextStyle(
                  fontSize: 12.5,
                  height: 1.4,
                  color: cs.onSurfaceVariant,
                ),
              ),
            ),
            crossFadeState:
                expanded ? CrossFadeState.showSecond : CrossFadeState.showFirst,
            duration: const Duration(milliseconds: 200),
          ),
        ],
      ),
    );
  }
}
