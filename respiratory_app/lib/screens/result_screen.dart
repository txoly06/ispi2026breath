import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';
import 'package:flutter_animate/flutter_animate.dart';

class ResultScreen extends StatelessWidget {
  final Map<String, double> results;

  const ResultScreen({super.key, required this.results});

  @override
  Widget build(BuildContext context) {
    // Ordenar resultados por probabilidade
    final sortedResults = results.entries.toList()
      ..sort((a, b) => b.value.compareTo(a.value));
    
    final topResult = sortedResults.first;
    final isNormal = topResult.key == 'Normal';
    
    // Cores baseadas no resultado
    final Color primaryColor = isNormal 
        ? const Color(0xFF00C853) // Verde para normal
        : const Color(0xFFFF5252); // Vermelho para doença
    
    final Color backgroundColor = isNormal
        ? const Color(0xFF1B3D2F)
        : const Color(0xFF3D1B1B);

    return Scaffold(
      backgroundColor: const Color(0xFF1A1A2E),
      body: SafeArea(
        child: Column(
          children: [
            // Header
            Padding(
              padding: const EdgeInsets.all(24.0),
              child: Row(
                children: [
                  IconButton(
                    icon: const Icon(Icons.arrow_back, color: Colors.white),
                    onPressed: () => Navigator.pop(context),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    'Resultado da Análise',
                    style: GoogleFonts.poppins(
                      fontSize: 20,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ),
                ],
              ),
            ),

            const Spacer(),

            // Resultado principal
            Container(
              margin: const EdgeInsets.symmetric(horizontal: 24),
              padding: const EdgeInsets.all(32),
              decoration: BoxDecoration(
                gradient: LinearGradient(
                  begin: Alignment.topLeft,
                  end: Alignment.bottomRight,
                  colors: [
                    backgroundColor,
                    backgroundColor.withOpacity(0.5),
                  ],
                ),
                borderRadius: BorderRadius.circular(30),
                border: Border.all(color: primaryColor.withOpacity(0.3), width: 2),
                boxShadow: [
                  BoxShadow(
                    color: primaryColor.withOpacity(0.2),
                    blurRadius: 30,
                    spreadRadius: 5,
                  ),
                ],
              ),
              child: Column(
                children: [
                  // Ícone
                  Container(
                    padding: const EdgeInsets.all(20),
                    decoration: BoxDecoration(
                      shape: BoxShape.circle,
                      color: primaryColor.withOpacity(0.2),
                    ),
                    child: Icon(
                      isNormal ? Icons.check_circle : Icons.warning_rounded,
                      size: 60,
                      color: primaryColor,
                    ),
                  ).animate()
                    .scale(delay: 200.ms, duration: 500.ms, curve: Curves.elasticOut),
                  
                  const SizedBox(height: 24),

                  // Diagnóstico
                  Text(
                    _translateLabel(topResult.key),
                    style: GoogleFonts.poppins(
                      fontSize: 32,
                      fontWeight: FontWeight.bold,
                      color: Colors.white,
                    ),
                  ).animate().fadeIn(delay: 400.ms),

                  const SizedBox(height: 8),

                  // Confiança
                  Text(
                    'Confiança: ${(topResult.value * 100).toStringAsFixed(1)}%',
                    style: GoogleFonts.poppins(
                      fontSize: 18,
                      color: Colors.white70,
                    ),
                  ).animate().fadeIn(delay: 600.ms),

                  const SizedBox(height: 24),

                  // Barra de confiança
                  ClipRRect(
                    borderRadius: BorderRadius.circular(10),
                    child: LinearProgressIndicator(
                      value: topResult.value,
                      backgroundColor: Colors.white12,
                      valueColor: AlwaysStoppedAnimation<Color>(primaryColor),
                      minHeight: 12,
                    ),
                  ).animate().scaleX(delay: 800.ms),
                ],
              ),
            ).animate().slideY(begin: 0.3, duration: 500.ms).fadeIn(),

            const SizedBox(height: 32),

            // Todas as probabilidades
            Container(
              margin: const EdgeInsets.symmetric(horizontal: 24),
              padding: const EdgeInsets.all(20),
              decoration: BoxDecoration(
                color: Colors.white.withOpacity(0.05),
                borderRadius: BorderRadius.circular(20),
                border: Border.all(color: Colors.white12),
              ),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(
                    'Probabilidades',
                    style: GoogleFonts.poppins(
                      fontSize: 16,
                      fontWeight: FontWeight.w600,
                      color: Colors.white70,
                    ),
                  ),
                  const SizedBox(height: 16),
                  ...sortedResults.map((entry) => _buildProbabilityRow(entry)),
                ],
              ),
            ).animate().fadeIn(delay: 1000.ms),

            const Spacer(),

            // Aviso
            Padding(
              padding: const EdgeInsets.all(24),
              child: Container(
                padding: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  color: Colors.amber.withOpacity(0.1),
                  borderRadius: BorderRadius.circular(12),
                  border: Border.all(color: Colors.amber.withOpacity(0.3)),
                ),
                child: Row(
                  children: [
                    const Icon(Icons.info_outline, color: Colors.amber, size: 20),
                    const SizedBox(width: 12),
                    Expanded(
                      child: Text(
                        'Este resultado é apenas indicativo. Consulte um médico para diagnóstico profissional.',
                        style: GoogleFonts.poppins(
                          fontSize: 12,
                          color: Colors.amber.shade200,
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),

            // Botão de nova gravação
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
              child: SizedBox(
                width: double.infinity,
                height: 56,
                child: ElevatedButton(
                  onPressed: () => Navigator.pop(context),
                  style: ElevatedButton.styleFrom(
                    backgroundColor: const Color(0xFF00D9FF),
                    foregroundColor: Colors.white,
                    shape: RoundedRectangleBorder(
                      borderRadius: BorderRadius.circular(16),
                    ),
                  ),
                  child: Text(
                    'Nova Análise',
                    style: GoogleFonts.poppins(
                      fontSize: 16,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildProbabilityRow(MapEntry<String, double> entry) {
    final percentage = (entry.value * 100).toStringAsFixed(1);
    final color = _getColorForLabel(entry.key);
    
    return Padding(
      padding: const EdgeInsets.only(bottom: 12),
      child: Row(
        children: [
          Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(
              color: color,
              shape: BoxShape.circle,
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              _translateLabel(entry.key),
              style: GoogleFonts.poppins(
                fontSize: 14,
                color: Colors.white70,
              ),
            ),
          ),
          Text(
            '$percentage%',
            style: GoogleFonts.poppins(
              fontSize: 14,
              fontWeight: FontWeight.w600,
              color: Colors.white,
            ),
          ),
        ],
      ),
    );
  }

  String _translateLabel(String label) {
    switch (label) {
      case 'Normal':
        return 'Normal';
      case 'Pneumonia':
        return 'Pneumonia';
      case 'Bronchitis':
        return 'Bronquite';
      default:
        return label;
    }
  }

  Color _getColorForLabel(String label) {
    switch (label) {
      case 'Normal':
        return const Color(0xFF00C853);
      case 'Pneumonia':
        return const Color(0xFFFF5252);
      case 'Bronchitis':
        return const Color(0xFFFF9800);
      default:
        return Colors.grey;
    }
  }
}
