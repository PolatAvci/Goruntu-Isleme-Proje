import 'dart:convert';
import 'dart:io';

import 'package:goruntu_proje/models/face_analysis.dart';
import 'package:http/http.dart' as http;

class FaceService {
  static Future<FaceAnalysis?> analyzeFace(File image) async {
    final uri = Uri.parse('http://10.40.125.99:5000/api/predict-all');

    final request = http.MultipartRequest('POST', uri);

    request.files.add(
      await http.MultipartFile.fromPath(
        'file', // backend parametre adı
        image.path,
      ),
    );

    final response = await request.send();

    if (response.statusCode != 200) {
      return null;
    }

    final String body = await response.stream.bytesToString();
    final jsonMap = json.decode(body);
    return FaceAnalysis.fromJson(jsonMap["data"]);
  }
}
