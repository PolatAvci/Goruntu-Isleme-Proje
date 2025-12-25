import 'package:flutter/material.dart';
import 'package:goruntu_proje/constants/app_theme.dart';
import 'package:goruntu_proje/pages/take_or_upload_photo_page.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  // This widget is the root of your application.
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Flutter Demo',
      theme: AppTheme.theme,
      home: const TakeOrUploadPhotoPage(),
    );
  }
}
