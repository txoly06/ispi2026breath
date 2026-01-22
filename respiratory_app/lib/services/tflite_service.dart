import 'dart:io';
import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import '../utils/constants.dart';
import 'audio_preprocessor.dart';

/// Serviço para carregar e executar inferência no modelo TFLite
class TfliteService {
  static TfliteService? _instance;
  Interpreter? _interpreter;
  List<String> _labels = [];
  bool _isInitialized = false;

  TfliteService._();

  /// Singleton pattern
  static TfliteService get instance {
    _instance ??= TfliteService._();
    return _instance!;
  }

  bool get isInitialized => _isInitialized;
  List<String> get labels => _labels;

  /// Inicializa o modelo TFLite e carrega os labels
  Future<void> initialize() async {
    if (_isInitialized) return;

    try {
      // Carregar modelo
      // Opções para TFLite
      var options = InterpreterOptions();
      // Em iOS/Android, isso tentará usar threads automaticamente.
      // Se tiver GPU delegate, poderia ser adicionado aqui, mas deixaremos padrão CPU para estabilidade.
      
      _interpreter = await Interpreter.fromAsset(AppConstants.modelPath, options: options);
      print('[TfliteService] Modelo carregado: ${AppConstants.modelPath}');
      
      var inputShape = _interpreter!.getInputTensor(0).shape;
      var outputShape = _interpreter!.getOutputTensor(0).shape;
      print('[TfliteService] Input shape esperado: $inputShape'); // Deve ser [1, 128, 157, 3]
      print('[TfliteService] Output shape esperado: $outputShape'); // Deve ser [1, 3]

      // Carregar labels
      final labelsData = await rootBundle.loadString(AppConstants.labelsPath);
      _labels = labelsData
          .split('\n')
          .where((line) => line.trim().isNotEmpty)
          .toList();
      print('[TfliteService] Labels carregados (${_labels.length}): $_labels');

      _isInitialized = true;
    } catch (e) {
      print('[TfliteService] ERRO FATAL ao inicializar IA: $e');
      // Não damos rethrow para não crashar o app na splash, mas a UI deve tratar isInitialized false.
    }
  }

  /// Pipeline completo de predição
  /// 
  /// 1. Processa áudio (WAV -> Mel Spectrogram)
  /// 2. Prepara input (2D -> 4D Tensor RGB Normalizado)
  /// 3. Roda inferência
  /// 4. Retorna probabilidades
  Future<Map<String, double>> predict(String audioPath) async {
    if (!_isInitialized || _interpreter == null) {
      await initialize();
      if (!_isInitialized) throw Exception('Falha ao inicializar serviço TFLite');
    }

    try {
      final stopWatch = Stopwatch()..start();
      
      // 1. Pré-processamento DSP (Dart puro)
      print('[TfliteService] Iniciando pré-processamento DSP...');
      final spectrogram = await AudioPreprocessor.instance.processAudio(audioPath);
      
      // 2. Preparar Tensor Input
      // Shape esperado: [1, 128, 157, 3]
      final inputTensor = _prepareInputTensor(spectrogram);
      
      // 3. Executar Inferência
      // Output buffer: [1, 3]
      var outputBuffer = List.generate(1, (_) => List.filled(_labels.length, 0.0));
      _interpreter!.run(inputTensor, outputBuffer);
      
      print('[TfliteService] Inferência concluída em ${stopWatch.elapsedMilliseconds}ms');
      
      // 4. Mapear resultados
      Map<String, double> results = {};
      for (int i = 0; i < _labels.length; i++) {
        results[_labels[i]] = outputBuffer[0][i];
      }
      
      return results;
      
    } catch (e) {
      print('[TfliteService] Erro na predição: $e');
      rethrow;
    }
  }

  /// Converte Log-Mel Spectrogram 2D [128, 157] para Tensor 4D [1, 128, 157, 3]
  /// Normaliza para [-1, 1] e replica canais para RGB.
  List<List<List<List<double>>>> _prepareInputTensor(List<List<double>> spec) {
    final height = AppConstants.inputHeight; // 128
    final width = AppConstants.inputWidth;   // 157
    final channels = AppConstants.inputChannels; // 3
    
    // Validação básica de dimensões
    if (spec.length != height) {
      print('[TfliteService] AVISO: Altura do espectrograma (${spec.length}) difere do esperado ($height)');
    }
    if (spec.isNotEmpty && spec[0].length != width) {
      print('[TfliteService] AVISO: Largura do espectrograma (${spec[0].length}) difere do esperado ($width)');
    }

    // Encontrar min/max para normalização [-1, 1]
    double minVal = double.infinity;
    double maxVal = double.negativeInfinity;
    
    for (var row in spec) {
      for (var val in row) {
        if (val < minVal) minVal = val;
        if (val > maxVal) maxVal = val;
      }
    }
    
    double range = maxVal - minVal;
    if (range.abs() < 1e-9) range = 1.0; // Evitar div por zero

    // Construir Tensor
    // [Batch=1]
    return List.generate(1, (b) {
      // [Height=128]
      return List.generate(height, (h) {
        // [Width=157]
        return List.generate(width, (w) {
          // [Channels=3] (RGB)
          return List.generate(channels, (c) {
            // Se indices fora do range (pode acontecer se spec for menor), usa 0 (pad)
            // Se spec for maior, corta.
            if (h < spec.length && w < spec[h].length) {
              double val = spec[h][w];
              // Min-Max Normalization -> [0, 1] -> [-1, 1]
              // X_norm = (X - min) / (max - min)
              // X_scaled = X_norm * 2 - 1
              double normalized = ((val - minVal) / range) * 2.0 - 1.0;
              return normalized;
            } else {
              return -1.0; // Pad value (silence/background in normalized space)
            }
          });
        });
      });
    });
  }

  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _isInitialized = false;
  }
}
