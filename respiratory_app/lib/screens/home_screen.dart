import 'package:flutter/material.dart';
import 'package:flutter_animate/flutter_animate.dart';
import 'package:google_fonts/google_fonts.dart';
import '../services/audio_service.dart';
import '../services/audio_preprocessor.dart';
import '../services/tflite_service.dart';
import '../utils/constants.dart';
import 'result_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> with SingleTickerProviderStateMixin {
  final AudioService _audioService = AudioService.instance;
  final TfliteService _tfliteService = TfliteService.instance;
  final AudioPreprocessor _preprocessor = AudioPreprocessor.instance;

  bool _isRecording = false;
  bool _isProcessing = false;
  String _statusText = 'Toque e segure para gravar';
  double _recordingProgress = 0.0;

  @override
  void initState() {
    super.initState();
    _initializeServices();
  }

  Future<void> _initializeServices() async {
    try {
      await _tfliteService.initialize();
      setState(() {
        _statusText = 'Pronto! Toque e segure para gravar';
      });
    } catch (e) {
      setState(() {
        _statusText = 'Erro ao carregar modelo: $e';
      });
    }
  }

  Future<void> _startRecording() async {
    try {
      await _audioService.startRecording();
      setState(() {
        _isRecording = true;
        _statusText = 'Gravando... Solte para parar';
      });

      // Simular progresso
      _simulateProgress();
    } catch (e) {
      setState(() {
        _statusText = 'Erro: $e';
      });
    }
  }

  void _simulateProgress() {
    const duration = Duration(milliseconds: 100);
    const maxSeconds = 5.0;
    
    Future.doWhile(() async {
      await Future.delayed(duration);
      if (!_isRecording) return false;
      
      setState(() {
        _recordingProgress += 0.1 / maxSeconds;
        if (_recordingProgress >= 1.0) _recordingProgress = 1.0;
      });
      
      return _isRecording && _recordingProgress < 1.0;
    });
  }

  Future<void> _stopRecordingAndProcess() async {
    if (!_isRecording) return;

    setState(() {
      _isRecording = false;
      _isProcessing = true;
      _statusText = 'Processando áudio...';
      _recordingProgress = 0.0;
    });

    try {
      // 1. Parar gravação
      final audioPath = await _audioService.stopRecording();
      if (audioPath == null) {
        throw Exception('Falha ao salvar gravação');
      }

      // 2. Analisar áudio (Preprocessing + Inferência)
      setState(() => _statusText = 'Analisando com IA...');
      
      // O predict agora encapsula todo o pipeline (DSP -> Tensor -> Modelo)
      final results = await _tfliteService.predict(audioPath);

      // 5. Navegar para tela de resultados
      if (mounted) {
        Navigator.push(
          context,
          MaterialPageRoute(
            builder: (_) => ResultScreen(results: results),
          ),
        );
      }
    } catch (e) {
      print('[HomeScreen] Erro: $e');
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Erro ao processar: $e'),
          backgroundColor: Colors.red,
        ),
      );
    } finally {
      setState(() {
        _isProcessing = false;
        _statusText = 'Pronto! Toque e segure para gravar';
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: const Color(0xFF1A1A2E),
      body: SafeArea(
        child: Column(
          children: [
            // Header
            Padding(
              padding: const EdgeInsets.all(24.0),
              child: Column(
                children: [
                  Text(
                    'Detector Respiratório',
                    style: GoogleFonts.poppins(
                      fontSize: 28,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                  const SizedBox(height: 8),
                  Text(
                    'Análise de sons respiratórios com IA',
                    style: GoogleFonts.poppins(
                      fontSize: 14,
                      color: Colors.white54,
                    ),
                  ),
                ],
              ),
            ),

            const Spacer(),

            // Botão de gravação
            GestureDetector(
              onLongPressStart: (_) => _startRecording(),
              onLongPressEnd: (_) => _stopRecordingAndProcess(),
              child: Stack(
                alignment: Alignment.center,
                children: [
                  // Círculo de progresso
                  if (_isRecording)
                    SizedBox(
                      width: AppConstants.recordButtonSize + 30,
                      height: AppConstants.recordButtonSize + 30,
                      child: CircularProgressIndicator(
                        value: _recordingProgress,
                        strokeWidth: 6,
                        valueColor: const AlwaysStoppedAnimation<Color>(
                          Color(0xFF00D9FF),
                        ),
                        backgroundColor: Colors.white12,
                      ),
                    ).animate(onPlay: (c) => c.repeat())
                      .shimmer(duration: 1500.ms, color: Colors.white24),

                  // Botão principal
                  Container(
                    width: AppConstants.recordButtonSize,
                    height: AppConstants.recordButtonSize,
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      gradient: LinearGradient(
                        begin: Alignment.topLeft,
                        end: Alignment.bottomRight,
                        colors: _isRecording
                            ? [const Color(0xFFFF4757), const Color(0xFFFF6B81)]
                            : [const Color(0xFF00D9FF), const Color(0xFF0097E6)],
                      ),
                      boxShadow: [
                        BoxShadow(
                          color: (_isRecording
                                  ? const Color(0xFFFF4757)
                                  : const Color(0xFF00D9FF))
                              .withOpacity(0.4),
                          blurRadius: 30,
                          spreadRadius: 5,
                        ),
                      ],
                    ),
                    child: Icon(
                      _isRecording ? Icons.stop : Icons.mic,
                      size: 50,
                      color: Colors.white,
                    ),
                  ).animate(target: _isRecording ? 1 : 0)
                    .scale(begin: const Offset(1, 1), end: const Offset(1.1, 1.1))
                    .then()
                    .scale(begin: const Offset(1.1, 1.1), end: const Offset(1, 1)),

                  // Loading overlay
                  if (_isProcessing)
                    Container(
                      width: AppConstants.recordButtonSize,
                      height: AppConstants.recordButtonSize,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        color: Colors.black54,
                      ),
                      child: const CircularProgressIndicator(
                        color: Colors.white,
                        strokeWidth: 3,
                      ),
                    ),
                ],
              ),
            ),

            const SizedBox(height: 32),

            // Status text
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 32),
              child: Text(
                _statusText,
                textAlign: TextAlign.center,
                style: GoogleFonts.poppins(
                  fontSize: 16,
                  color: Colors.white70,
                ),
              ),
            ).animate().fadeIn(delay: 200.ms),

            const Spacer(),

            // Instruções
            Container(
              margin: const EdgeInsets.all(24),
              padding: const EdgeInsets.all(20),
              decoration: BoxDecoration(
                color: Colors.white.withOpacity(0.05),
                borderRadius: BorderRadius.circular(20),
                border: Border.all(color: Colors.white12),
              ),
              child: Column(
                children: [
                  _buildInstructionRow(Icons.touch_app, 'Segure o botão para gravar'),
                  const SizedBox(height: 12),
                  _buildInstructionRow(Icons.timer, 'Grave por 5 segundos'),
                  const SizedBox(height: 12),
                  _buildInstructionRow(Icons.analytics, 'Receba o diagnóstico'),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildInstructionRow(IconData icon, String text) {
    return Row(
      children: [
        Icon(icon, color: const Color(0xFF00D9FF), size: 20),
        const SizedBox(width: 12),
        Text(
          text,
          style: GoogleFonts.poppins(
            fontSize: 14,
            color: Colors.white60,
          ),
        ),
      ],
    );
  }

  @override
  void dispose() {
    _audioService.dispose();
    _tfliteService.dispose();
    super.dispose();
  }
}
