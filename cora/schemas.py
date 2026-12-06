from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Identity(StrictModel):
    email: str | None = Field(default=None, max_length=254)
    first_name: str | None = Field(default=None, max_length=100)
    last_name: str | None = Field(default=None, max_length=100)
    zip: str | None = Field(default=None, max_length=20)

    @model_validator(mode="after")
    def complete(self):
        if not self.email and not all([self.first_name, self.last_name, self.zip]):
            raise ValueError("Provide email, or first_name + last_name + zip.")
        return self


class ChatRequest(StrictModel):
    message: str = Field(min_length=1, max_length=6000)
    identity: Identity | None = None
    confirmation_id: str | None = Field(default=None, max_length=100)


Action = Literal[
    "ask", "get_order_details", "get_user_details", "get_product_details",
    "cancel_pending_order", "modify_pending_order_address", "modify_pending_order_payment",
    "modify_pending_order_items", "return_delivered_order_items", "exchange_delivered_order_items",
    "modify_user_address", "transfer_to_human_agents",
]


class Plan(StrictModel):
    action: Action
    arguments: dict[str, Any] = Field(default_factory=dict)
    reply: str = Field(default="", max_length=2000)


class Address(StrictModel):
    address1: str = Field(min_length=1, max_length=200)
    address2: str = Field(default="", max_length=200)
    city: str = Field(min_length=1, max_length=100)
    state: str = Field(min_length=1, max_length=100)
    country: str = Field(min_length=1, max_length=100)
    zip: str = Field(min_length=1, max_length=20)


class OrderArgs(StrictModel):
    order_id: str = Field(min_length=1, max_length=100)


class UserArgs(StrictModel):
    user_id: str = Field(min_length=1, max_length=100)


class ProductArgs(StrictModel):
    product_id: str = Field(min_length=1, max_length=100)


class CancelArgs(OrderArgs):
    reason: Literal["no longer needed", "ordered by mistake"]


class AddressArgs(Address, OrderArgs):
    pass


class UserAddressArgs(Address, UserArgs):
    pass


class PaymentArgs(OrderArgs):
    payment_method_id: str = Field(min_length=1, max_length=100)


class ReturnArgs(PaymentArgs):
    item_ids: list[str] = Field(min_length=1, max_length=100)


class ItemsArgs(ReturnArgs):
    new_item_ids: list[str] = Field(min_length=1, max_length=100)


class TransferArgs(StrictModel):
    summary: str = Field(min_length=1, max_length=2000)


ARGUMENT_TYPES = {
    "get_order_details": OrderArgs, "get_user_details": UserArgs,
    "get_product_details": ProductArgs, "cancel_pending_order": CancelArgs,
    "modify_pending_order_address": AddressArgs, "modify_user_address": UserAddressArgs,
    "modify_pending_order_payment": PaymentArgs, "modify_pending_order_items": ItemsArgs,
    "return_delivered_order_items": ReturnArgs, "exchange_delivered_order_items": ItemsArgs,
    "transfer_to_human_agents": TransferArgs,
}
WRITES = frozenset({
    "cancel_pending_order", "modify_pending_order_address", "modify_pending_order_payment",
    "modify_pending_order_items", "return_delivered_order_items", "exchange_delivered_order_items",
    "modify_user_address",
})
