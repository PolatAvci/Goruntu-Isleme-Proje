class Response<T> {
  final int status;
  final bool success;
  final T? data;
  final String? message;

  Response({
    required this.status,
    required this.success,
    this.data,
    this.message,
  });

  factory Response.fromJson(Map<String, dynamic> json, {T? data}) {
    return Response<T>(
      status: json['status'] as int,
      success: json['success'] as bool,
      data: data,
      message: json['message'] as String?,
    );
  }
}
