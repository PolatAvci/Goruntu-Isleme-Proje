import 'package:flutter/material.dart';

class Button extends StatelessWidget {
  final EdgeInsetsGeometry? padding;
  final Color? backgroundColor;
  final Color? foregroundColor;
  final String text;
  final double borderRadius;
  final double width;
  final TextStyle? textStyle;
  final double height;
  final double? elevation;
  final double? pressedElevation;
  final VoidCallback? onPressed;

  const Button({
    super.key,
    this.padding,
    this.backgroundColor,
    this.foregroundColor,
    required this.text,
    this.borderRadius = 12.0,
    this.width = double.infinity,
    this.textStyle,
    this.height = 48.0,
    this.onPressed,
    this.elevation,
    this.pressedElevation, // yeni parametre
  });

  @override
  Widget build(BuildContext context) {
    return Padding(
      padding: padding ?? const EdgeInsets.all(8.0),
      child: SizedBox(
        width: width,
        height: height,
        child: ElevatedButton(
          onPressed: onPressed,
          style: ButtonStyle(
            backgroundColor: WidgetStateProperty.all(
              backgroundColor ?? Theme.of(context).colorScheme.primary,
            ),
            shape: WidgetStateProperty.all(
              RoundedRectangleBorder(
                borderRadius: BorderRadius.circular(borderRadius),
              ),
            ),
            elevation: WidgetStateProperty.resolveWith<double?>((states) {
              if (states.contains(WidgetState.pressed)) {
                return pressedElevation ?? 8; // tıklanınca
              }
              return elevation ?? 2; // normal hâli
            }),
          ),
          child: Text(
            text,
            style:
                textStyle ??
                Theme.of(context).textTheme.labelMedium?.copyWith(
                  color:
                      foregroundColor ??
                      Theme.of(context).colorScheme.onPrimary,
                ),
          ),
        ),
      ),
    );
  }
}
