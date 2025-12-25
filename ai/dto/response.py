class Response:
    def __init__(self, status, isSuccess, data= None, message=""):
        self.status = status
        self.isSuccess = isSuccess
        self.data = data
        self.message = message
    

    @staticmethod
    def success(data=None, message=""):
        return Response(status=200, isSuccess=True, data=data, message=message)

    @staticmethod
    def error(status=500, message="An error occurred"):
        return Response(status=status, isSuccess=False, data=None, message=message)

    def to_dict(self):
        return {
            "status": self.status,
            "isSuccess": self.isSuccess,
            "data": self.data,
            "message": self.message
        }

