from .errors import (InvalidMessageError, EmptyResponseError, InvalidModelError)

def validate_message(text: str) -> None:
    if not isinstance(text, str):
        raise TypeError("Message must be a string.")

    if not text.strip():
        raise InvalidMessageError("Message cannot be empty.")

def validate_reply(reply: str) -> None:
    if not isinstance(reply, str):
        raise TypeError("Model reply must be a string.")

    if not reply.strip():
        raise EmptyResponseError("Model returned an empty reply.")

def require_model[T](resource: object, expected: type[T], name: str) -> T:
    if not isinstance(resource, expected):
        raise InvalidModelError(f"Model '{name}' must be a {expected.__name__}.")
    
    return resource

def require_key[T](mapping: dict[str, T], name: str, category: str) -> T:
    # Retrieve and validate registered value
    value = mapping.get(name)

    if value is None:
        raise KeyError(f"Unknown {category}: {name}.")
    
    return value