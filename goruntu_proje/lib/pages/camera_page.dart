import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:goruntu_proje/components/custom_dialog.dart';

class CameraPage extends StatefulWidget {
  const CameraPage({super.key});

  @override
  State<CameraPage> createState() => _CameraPageState();
}

class _CameraPageState extends State<CameraPage> with WidgetsBindingObserver {
  File? _imageFile;
  CameraController? _cameraController;
  List<CameraDescription> _cameras = [];
  int _selectedCameraIndex = 0;

  @override
  void initState() {
    super.initState();
    setupCameraController();
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    super.didChangeAppLifecycleState(state);
    if (_cameraController == null || !_cameraController!.value.isInitialized) {
      return;
    }

    if (state == AppLifecycleState.inactive) {
      _cameraController?.dispose();
    } else if (state == AppLifecycleState.resumed) {
      setupCameraController();
    }
  }

  Future<void> setupCameraController() async {
    _cameras = await availableCameras();

    if (_cameras.isNotEmpty) {
      final frontCamera = _cameras.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.front,
        orElse: () => _cameras.first,
      );

      _selectedCameraIndex = _cameras.indexOf(frontCamera);

      setState(() {
        _cameraController = CameraController(
          frontCamera,
          ResolutionPreset.high,
          enableAudio: false,
        );
      });
    }

    _cameraController
        ?.initialize()
        .then((_) {
          if (!mounted) return;
          setState(() {});
        })
        .catchError((error) {
          if (!mounted) return;
          onError(context).then((_) {
            if (!mounted) return;
            Navigator.of(
              context,
            ).popUntil((route) => route.isFirst); // ilk sayfaya dön
          });
        });
  }

  Future<void> switchCamera() async {
    if (_cameras.isNotEmpty) {
      _selectedCameraIndex = (_selectedCameraIndex + 1) % _cameras.length;

      final newCamera = _cameras[_selectedCameraIndex];
      _cameraController = CameraController(
        newCamera,
        ResolutionPreset.high,
        enableAudio: false,
      );

      _cameraController
          ?.initialize()
          .then((_) {
            if (!mounted) return;
            setState(() {});
          })
          .catchError((error) {
            if (!mounted) return;
            onError(context).then((_) {
              if (!mounted) return;
              Navigator.of(
                context,
              ).popUntil((route) => route.isFirst); // ilk sayfaya dön
            });
          });
    }
  }

  Future<void> onError(BuildContext context) async {
    await showDialog(
      context: context,
      builder: (context) => CustomDialog(
        message: "An error occurred while starting the camera.",
        onPressed: () {
          Navigator.of(context).pop();
        },
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    if (_cameraController == null || !_cameraController!.value.isInitialized) {
      return Scaffold(
        appBar: AppBar(),
        body: const Center(child: CircularProgressIndicator()),
      );
    }

    return Scaffold(
      body: SafeArea(
        child: Stack(
          children: [
            // Kamera veya çekilmiş fotoğraf (fade animasyonlu)
            Center(
              child: AnimatedSwitcher(
                duration: const Duration(milliseconds: 300),
                child: _imageFile == null
                    ? CameraPreview(
                        _cameraController!,
                        key: ValueKey(_cameraController!.description.name),
                      )
                    : Image.file(_imageFile!, fit: BoxFit.cover),
              ),
            ),

            // Overlay yüz şablonu
            if (_imageFile == null)
              Center(
                child: SizedBox(
                  width: double.infinity,
                  child: IgnorePointer(
                    child: Opacity(
                      opacity: 0.5,
                      child: Image.asset(
                        "assets/images/face_template.png",
                        fit: BoxFit.cover,
                      ),
                    ),
                  ),
                ),
              ),

            // Alt butonlar
            Positioned(
              bottom: 30,
              left: 0,
              right: 0,
              child: Center(
                child: _imageFile == null
                    ? Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          FloatingActionButton(
                            heroTag: "switchCamera",
                            backgroundColor: Theme.of(
                              context,
                            ).colorScheme.surface,
                            onPressed: switchCamera,
                            child: Icon(
                              Icons.cameraswitch,
                              color: Theme.of(context).colorScheme.onSurface,
                            ),
                          ),
                          const SizedBox(width: 20),
                          FloatingActionButton(
                            heroTag: "takePhoto",
                            backgroundColor: Theme.of(
                              context,
                            ).colorScheme.surface,
                            onPressed: () async {
                              final XFile? imageFile = await _cameraController
                                  ?.takePicture();
                              await _cameraController?.pausePreview();
                              if (imageFile != null) {
                                setState(() {
                                  _imageFile = File(imageFile.path);
                                });
                              }
                            },
                            child: Icon(
                              Icons.camera_alt,
                              color: Theme.of(context).colorScheme.onSurface,
                            ),
                          ),
                        ],
                      )
                    : Row(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          ElevatedButton(
                            style: ElevatedButton.styleFrom(
                              backgroundColor: Theme.of(
                                context,
                              ).colorScheme.surface,
                              foregroundColor: Theme.of(
                                context,
                              ).colorScheme.onSurface,
                            ),
                            onPressed: () async {
                              setState(() {
                                _imageFile = null;
                              });
                              await _cameraController?.resumePreview();
                            },
                            child: Text(
                              "Retake",
                              style: Theme.of(context).textTheme.labelMedium
                                  ?.copyWith(
                                    color: Theme.of(
                                      context,
                                    ).colorScheme.onSurface,
                                  ),
                            ),
                          ),
                          const SizedBox(width: 30),
                          ElevatedButton(
                            style: ElevatedButton.styleFrom(
                              backgroundColor: Theme.of(
                                context,
                              ).colorScheme.primary,
                              foregroundColor: Theme.of(
                                context,
                              ).colorScheme.onPrimary,
                            ),
                            onPressed: () {
                              Navigator.pop(context, _imageFile);
                            },
                            child: Text(
                              "Accept",
                              style: Theme.of(context).textTheme.labelMedium
                                  ?.copyWith(
                                    color: Theme.of(
                                      context,
                                    ).colorScheme.onPrimary,
                                  ),
                            ),
                          ),
                        ],
                      ),
              ),
            ),

            // Kapat butonu
            Positioned(
              top: 10,
              right: 10,
              child: IconButton(
                icon: Icon(
                  Icons.close,
                  color: Theme.of(context).colorScheme.onSurface,
                ),
                onPressed: () {
                  Navigator.pop(context);
                },
              ),
            ),
          ],
        ),
      ),
    );
  }
}
