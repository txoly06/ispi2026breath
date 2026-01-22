import 'dart:io';
import 'dart:async';
import 'package:path_provider/path_provider.dart';
import 'package:record/record.dart';
import 'package:permission_handler/permission_handler.dart';
import '../utils/constants.dart';

/// Serviço para gravação de áudio
class AudioService {
  static AudioService? _instance;
  final AudioRecorder _recorder = AudioRecorder();
  bool _isRecording = false;
  String? _currentRecordingPath;

  AudioService._();

  static AudioService get instance {
    _instance ??= AudioService._();
    return _instance!;
  }

  bool get isRecording => _isRecording;
  String? get currentRecordingPath => _currentRecordingPath;

  /// Solicita permissão de microfone
  Future<bool> requestPermission() async {
    final status = await Permission.microphone.request();
    return status.isGranted;
  }

  /// Verifica se tem permissão de microfone
  Future<bool> hasPermission() async {
    return await Permission.microphone.isGranted;
  }

  /// Inicia a gravação de áudio
  /// 
  /// Grava em formato WAV a 16kHz mono
  Future<void> startRecording() async {
    if (_isRecording) return;

    // Verificar permissão
    if (!await hasPermission()) {
      final granted = await requestPermission();
      if (!granted) {
        throw Exception('Permissão de microfone negada');
      }
    }

    // Verificar se recorder está disponível
    if (!await _recorder.hasPermission()) {
      throw Exception('Recorder não tem permissão');
    }

    // Obter diretório temporário
    final tempDir = await getTemporaryDirectory();
    final timestamp = DateTime.now().millisecondsSinceEpoch;
    _currentRecordingPath = '${tempDir.path}/recording_$timestamp.wav';

    // Configurar gravação
    await _recorder.start(
      const RecordConfig(
        encoder: AudioEncoder.wav,
        sampleRate: AppConstants.sampleRate,
        numChannels: 1, // Mono
        bitRate: 256000,
      ),
      path: _currentRecordingPath!,
    );

    _isRecording = true;
    print('[AudioService] Gravação iniciada: $_currentRecordingPath');

    // Auto-stop após duração máxima
    Future.delayed(Duration(seconds: AppConstants.audioDuration.toInt() + 1), () {
      if (_isRecording) {
        stopRecording();
      }
    });
  }

  /// Para a gravação e retorna o caminho do arquivo
  Future<String?> stopRecording() async {
    if (!_isRecording) return null;

    final path = await _recorder.stop();
    _isRecording = false;
    
    print('[AudioService] Gravação finalizada: $path');
    return path;
  }

  /// Cancela a gravação atual
  Future<void> cancelRecording() async {
    if (_isRecording) {
      await _recorder.stop();
      _isRecording = false;
      
      // Deletar arquivo se existir
      if (_currentRecordingPath != null) {
        final file = File(_currentRecordingPath!);
        if (await file.exists()) {
          await file.delete();
        }
      }
    }
  }

  /// Libera recursos
  void dispose() {
    _recorder.dispose();
  }
}
