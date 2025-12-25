import 'package:flutter/material.dart';

class CustomDialog extends StatelessWidget {
  final String message;
  final String buttonText;
  final VoidCallback? onPressed;
  final Widget? child;

  const CustomDialog({
    super.key,
    required this.message,
    this.buttonText = "Ok",
    this.onPressed,
    this.child,
  });

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      backgroundColor: Theme.of(context).colorScheme.surface,
      content:
          child ?? Text(message, style: Theme.of(context).textTheme.bodyMedium),
      actions: [TextButton(onPressed: onPressed, child: Text(buttonText))],
    );
  }
}
