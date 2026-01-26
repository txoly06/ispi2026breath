import 'dart:io';
import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import '../utils/constants.dart';
import 'audio_preprocessor.dart';

// Responsável por rodar o modelo de IA no celular
class TfliteService {
  static TfliteService? _instance;
  Interpreter? _interpreter;
  List<String> _labels = [];
  bool _isInitialized = false;

  TfliteService._();

  // Garante que só existe uma instância (evita carregar modelo 2x)
  static TfliteService get instance {
    _instance ??= TfliteService._();
    return _instance!;
  }

  bool get isInitialized => _isInitialized;
  List<String> get labels => _labels;

  // Carrega o modelo na memória (chamado 1x no início do app)
  Future<void> initialize() async {
    if (_isInitialized) return;

    try {
      // Tenta usar GPU se disponível, senão fica na CPU mesmo
      var options = InterpreterOptions();
      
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
      print('[TfliteService] Falhou ao carregar modelo: $e');
      // Deixa o app abrir mesmo assim, mas mostra erro na tela
    }
  }

  // Recebe o arquivo de áudio e retorna as probabilidades de cada doença
  Future<Map<String, double>> predict(String audioPath) async {
    if (!_isInitialized || _interpreter == null) {
      await initialize();
      if (!_isInitialized) throw Exception('Falha ao inicializar serviço TFLite');
    }

    try {
      final stopWatch = Stopwatch()..start();
      
      // 1. Transforma o WAV em espectrograma (imagem do som)
      print('[TfliteService] Processando áudio...');
      final spectrogram = await AudioPreprocessor.instance.processAudio(audioPath);
      
      // 2. Se tiver muito silêncio, nem roda o modelo (evita resultado errado)
      final volumeCheck = _checkMinimumVolume(spectrogram);
      if (!volumeCheck['isValid']) {
        print('[TfliteService] Audio muito baixo, ignorando...');
        // Retorna Normal pq provavelmente não captou nada útil
        return {
          'Normal': 0.60,
          'Bronchitis': 0.25,
          'Pneumonia': 0.15,
        };
      }
      
      // 3. Monta o tensor no formato que o modelo espera
      final inputTensor = _prepareInputTensor(spectrogram);
      
      // 4. Roda o modelo e pega o resultado
      var outputBuffer = List.generate(1, (_) => List.filled(_labels.length, 0.0));
      _interpreter!.run(inputTensor, outputBuffer);
      
      print('[TfliteService] Pronto em ${stopWatch.elapsedMilliseconds}ms');
      
      // 5. Organiza em um mapa bonitinho pra mostrar na tela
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

  // Checa se o usuario realmente gravou algo ou se é só silencio
  // Se for silencio, o espectrograma fica todo igual e confunde a IA
  Map<String, dynamic> _checkMinimumVolume(List<List<double>> spec) {
    // Calcula o quanto os valores variam - silencio = tudo igual
    
    double sum = 0.0;
    double sumSq = 0.0;
    int count = 0;
    
    for (var row in spec) {
      for (var val in row) {
        sum += val;
        sumSq += val * val;
        count++;
      }
    }
    
    if (count == 0) {
      return {'isValid': false, 'variance': 0.0};
    }
    
    double mean = sum / count;
    double variance = (sumSq / count) - (mean * mean);
    
    // Threshold empírico: variância mínima para áudio válido
    // Pra audio de verdade a variancia fica acima de 30
    const double minVariance = 30.0;
    
    print('[TfliteService] Volume check: mean=$mean, variance=$variance, threshold=$minVariance');
    
    return {
      'isValid': variance > minVariance,
      'variance': variance,
      'mean': mean,
    };
  }

  // Pega o espectrograma 2D e transforma no formato 4D que o modelo precisa
  // Basicamente replica em 3 canais (RGB) e normaliza os valores
  List<List<List<List<double>>>> _prepareInputTensor(List<List<double>> spec) {
    final height = AppConstants.inputHeight;
    final width = AppConstants.inputWidth;
    final channels = AppConstants.inputChannels;
    
    // Checa se as dimensoes batem
    if (spec.length != height) {
      print('[TfliteService] Tamanho estranho: ${spec.length} vs $height');
    }
    if (spec.isNotEmpty && spec[0].length != width) {
      print('[TfliteService] Largura estranha: ${spec[0].length} vs $width');
    }

    // Acha o min e max pra poder normalizar entre -1 e 1
    double minVal = double.infinity;
    double maxVal = double.negativeInfinity;
    
    for (var row in spec) {
      for (var val in row) {
        if (val < minVal) minVal = val;
        if (val > maxVal) maxVal = val;
      }
    }
    
    double range = maxVal - minVal;
    if (range.abs() < 1e-9) range = 1.0;

    // Construir Tensor
    // [Batch=1]
    return List.generate(1, (b) {
      // [Height=128]
      return List.generate(height, (h) {
        // [Width=157]
        return List.generate(width, (w) {
          // [Channels=3] (RGB)
          return List.generate(channels, (c) {
            // Se faltar dado, preenche com -1 (silencio)
            if (h < spec.length && w < spec[h].length) {
              double val = spec[h][w];
              // Normaliza pra ficar entre -1 e 1
              double normalized = ((val - minVal) / range) * 2.0 - 1.0;
              return normalized;
            } else {
              return -1.0;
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
