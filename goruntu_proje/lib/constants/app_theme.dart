import 'package:flutter/material.dart';

abstract class AppTheme {
  static final theme = ThemeData(
    useMaterial3: false,
    fontFamily: "WorkSans",
    appBarTheme: AppBarTheme(
      foregroundColor: const Color(0xFF4A739C),
      backgroundColor: const Color(0xFFF7FAFC),
      elevation: 0,
    ),
    colorScheme: ColorScheme.fromSeed(
      seedColor: const Color(0xFF248CF2),
      primary: const Color(0xFF248CF2),
      onPrimary: Colors.white,
      secondary: const Color(0xFFE8EDF5),
      surface: const Color(0xFFF7FAFC),
      onSurface: const Color(0xFF4A739C),
      onInverseSurface: const Color(0xFF0D141C),
      outline: const Color(0xFFD1DBE8),
      primaryContainer: const Color(0xFFE8EDF5),
      onPrimaryContainer: Colors.black45,
      shadow: Colors.black45,
    ),
    scaffoldBackgroundColor: const Color(0xFFF7FAFC),
    textTheme: TextTheme(
      labelSmall: TextStyle(
        // bottom navigation bar label text style
        fontSize: 12,
        fontWeight: FontWeight.w500,
        color: const Color(0xFF4A739C),
      ),
      labelMedium: TextStyle(
        // button text style
        fontSize: 16,
        fontWeight: FontWeight.w700,
        color: const Color(0xFF0D141C),
      ),
      headlineMedium: TextStyle(
        // main title text style
        fontSize: 28,
        fontWeight: FontWeight.w700,
        color: const Color(0xFF0D141C),
      ),
      headlineSmall: TextStyle(
        // subtitle text style
        fontSize: 18,
        fontWeight: FontWeight.w700,
        color: const Color(0xFF0D141C),
      ),
      titleSmall: TextStyle(
        // title text style
        fontSize: 16,
        fontWeight: FontWeight.w700,
        color: const Color(0xFF0D141C),
      ),
      bodyMedium: TextStyle(
        // body text style
        fontSize: 16,
        fontWeight: FontWeight.w400,
        color: const Color(0xFF0D141C),
      ),
      bodySmall: TextStyle(
        // small text style
        fontSize: 14,
        fontWeight: FontWeight.w400,
        color: const Color(0xFF4A739C),
      ),
    ),
  );

  static final darkTheme = ThemeData(
    useMaterial3: false,
    fontFamily: "WorkSans",
    appBarTheme: AppBarTheme(
      foregroundColor: const Color(0xFF8FADCC),
      backgroundColor: const Color(0xFF0F1A24),
      elevation: 0,
    ),
    colorScheme: ColorScheme.fromSeed(
      seedColor: const Color(0xFF0A66C2),
      primary: const Color(0xFF0A66C2),
      onPrimary: Colors.white,
      secondary: const Color(0xFF21364A),
      surface: const Color(0xFF0F1A24),
      onSurface: const Color(0xFF8FADCC),
      onInverseSurface: Colors.white,
      outline: const Color(0xFF304D69),
      primaryContainer: const Color(0xFF0A66C2).withValues(alpha: 0.7),
      onPrimaryContainer: Colors.white,
      shadow: Colors.black45,
    ),
    scaffoldBackgroundColor: const Color(0xFF0F1A24),
    textTheme: TextTheme(
      labelSmall: TextStyle(
        // bottom navigation bar label text style
        fontSize: 12,
        fontWeight: FontWeight.w500,
        color: Colors.white,
      ),
      labelMedium: TextStyle(
        // button text style
        fontSize: 16,
        fontWeight: FontWeight.w700,
        color: Colors.white,
      ),
      headlineMedium: TextStyle(
        // main title text style
        fontSize: 28,
        fontWeight: FontWeight.w700,
        color: Colors.white,
      ),
      headlineSmall: TextStyle(
        // subtitle text style
        fontSize: 18,
        fontWeight: FontWeight.w700,
        color: Colors.white,
      ),
      titleSmall: TextStyle(
        // title text style
        fontSize: 16,
        fontWeight: FontWeight.w700,
        color: Colors.white,
      ),
      bodyMedium: TextStyle(
        // body text style
        fontSize: 16,
        fontWeight: FontWeight.w400,
        color: Colors.white,
      ),
      bodySmall: TextStyle(
        // small text style
        fontSize: 14,
        fontWeight: FontWeight.w400,
        color: const Color(0xFF8FADCC),
      ),
    ),
  );
}
