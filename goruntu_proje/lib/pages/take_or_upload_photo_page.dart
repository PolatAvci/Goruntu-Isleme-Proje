import 'dart:io';
import 'package:flutter/material.dart';
import 'package:goruntu_proje/components/button.dart';
import 'package:goruntu_proje/pages/camera_page.dart';
import 'package:goruntu_proje/pages/result_page.dart';
import 'package:image_picker/image_picker.dart';
import 'package:shared_preferences/shared_preferences.dart';

class TakeOrUploadPhotoPage extends StatefulWidget {
  const TakeOrUploadPhotoPage({super.key});

  @override
  State<TakeOrUploadPhotoPage> createState() => _TakeOrUploadPhotoPageState();
}

class _TakeOrUploadPhotoPageState extends State<TakeOrUploadPhotoPage> {
  File? _selectedImage;
  final ImagePicker _picker = ImagePicker();

  Future<void> _pickImage({ImageSource source = ImageSource.gallery}) async {
    final XFile? pickedFile = await _picker.pickImage(
      source: source,
      preferredCameraDevice: CameraDevice.front,
    );

    if (pickedFile != null) {
      setState(() {
        _selectedImage = File(pickedFile.path);
      });
    }
  }

  Future<void> showWarningAndNavigateCameraPage(BuildContext context) async {
    final preferences = await SharedPreferences.getInstance();
    bool dontShowAgain =
        preferences.getBool('dontShowCameraInstructions') ?? false;

    if (!context.mounted) return;

    if (!dontShowAgain) {
      bool isConfirmed = false;
      bool localDontShowAgain = false;

      await showDialog(
        context: context,
        barrierDismissible: false, // kullanıcı onaylamadan kapatamasın
        builder: (context) {
          return StatefulBuilder(
            builder: (context, setState) {
              return AlertDialog(
                backgroundColor: Theme.of(context).colorScheme.surface,
                title: Text(
                  "Camera Instructions",
                  style: Theme.of(context).textTheme.headlineSmall,
                ),
                content: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      "• For best results, avoid wearing makeup.",
                      style: Theme.of(context).textTheme.bodyMedium,
                    ),
                    const SizedBox(height: 8),
                    Text(
                      "• Position your face within the indicated area.",
                      style: Theme.of(context).textTheme.bodyMedium,
                    ),
                    const SizedBox(height: 8),
                    Text(
                      "• Take the photo in a well-lit environment.",
                      style: Theme.of(context).textTheme.bodyMedium,
                    ),
                    const SizedBox(height: 16),
                    Row(
                      children: [
                        Checkbox(
                          activeColor: Theme.of(context).colorScheme.primary,
                          side: BorderSide(
                            color: Theme.of(context).colorScheme.onSurface,
                          ),
                          value: localDontShowAgain,
                          onChanged: (value) {
                            setState(() {
                              localDontShowAgain = value ?? false;
                            });
                          },
                        ),
                        Expanded(
                          child: Text(
                            "Don't show again",
                            style: Theme.of(context).textTheme.bodyMedium,
                          ),
                        ),
                      ],
                    ),
                  ],
                ),
                actions: [
                  TextButton(
                    onPressed: () {
                      isConfirmed = false;
                      Navigator.pop(context);
                    },
                    child: Text(
                      "Cancel",
                      style: Theme.of(context).textTheme.labelMedium,
                    ),
                  ),
                  ElevatedButton(
                    onPressed: () {
                      isConfirmed = true;
                      preferences.setBool(
                        'dontShowCameraInstructions',
                        localDontShowAgain,
                      );
                      Navigator.pop(context);
                    },
                    child: Text(
                      "Proceed",
                      style: Theme.of(context).textTheme.labelMedium?.copyWith(
                        color: Theme.of(context).colorScheme.onPrimary,
                      ),
                    ),
                  ),
                ],
              );
            },
          );
        },
      );

      if (isConfirmed && context.mounted) {
        navigateCameraPage(context);
      }
    } else {
      navigateCameraPage(context);
    }
  }

  void navigateCameraPage(BuildContext context) {
    Navigator.push(
      context,
      MaterialPageRoute(builder: (context) => const CameraPage()),
    ).then((file) {
      if (file != null && file is File) {
        setState(() {
          _selectedImage = file;
        });
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        centerTitle: true,
        title: Text(
          'Skin Analysis',
          style: Theme.of(context).textTheme.headlineSmall,
        ),
      ),
      body: SafeArea(
        child: LayoutBuilder(
          builder: (context, constraints) {
            return SingleChildScrollView(
              child: Center(
                child: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 16.0),
                  child: ConstrainedBox(
                    constraints: BoxConstraints(
                      minHeight: constraints.maxHeight,
                      maxWidth: 500,
                    ),
                    child: IntrinsicHeight(
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.center,
                        children: [
                          Text(
                            'Take a selfie or upload a photo',
                            textAlign: TextAlign.center,
                            style: Theme.of(context).textTheme.headlineMedium,
                          ),
                          const SizedBox(height: 20),
                          Text(
                            "Ensure your face is well-lit and clearly visible for accurate analysis.",
                            textAlign: TextAlign.center,
                            style: Theme.of(context).textTheme.bodyMedium,
                          ),
                          const SizedBox(height: 20),
                          Expanded(
                            child: ClipRRect(
                              borderRadius: BorderRadius.circular(12),
                              child: _selectedImage != null
                                  ? Image.file(
                                      _selectedImage!,
                                      fit: BoxFit.cover,
                                    )
                                  : Image.asset(
                                      "assets/images/take_or_upload_photo.png",
                                      fit: BoxFit.cover,
                                    ),
                            ),
                          ),
                          const SizedBox(height: 20),
                          _selectedImage != null
                              ? Button(
                                  text: "Confirm",
                                  onPressed: () {
                                    Navigator.push(
                                      context,
                                      MaterialPageRoute(
                                        builder: (context) => ResultPageBuilder(
                                          image: _selectedImage!,
                                        ),
                                      ),
                                    );
                                  },
                                  padding: EdgeInsets.zero,
                                )
                              : const SizedBox.shrink(),
                          const SizedBox(height: 10),
                          Button(
                            text: "Take a Selfie",
                            onPressed: () {
                              showWarningAndNavigateCameraPage(context);
                            },
                            padding: EdgeInsets.zero,
                          ),
                          const SizedBox(height: 10),
                          Button(
                            text: "Upload from Gallery",
                            onPressed: () {
                              _pickImage();
                            },
                            backgroundColor: Theme.of(
                              context,
                            ).colorScheme.secondary,
                            textStyle: Theme.of(context).textTheme.labelMedium,
                            padding: EdgeInsets.zero,
                          ),
                          const SizedBox(height: 8),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            );
          },
        ),
      ),
    );
  }
}
