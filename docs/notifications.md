# Notifications

The daemon can notify you when a deployment needs attention. Desktop notifications are built in. Other channels, such
as email or a chat, can be added with a short Python class.

Notifications are off by default. Add a notifier to [`config.toml`](configuration.md):

```toml
[notify.desktop]
use = "desktop"
on = ["failed", "halted", "orders", "trouble"]
```

Restart the daemon to apply the change, and send a test:

```sh
strata notify
```

## Settings

Each notifier has its own `[notify.NAME]` section. The name is up to you.

| Key | Default | Description |
|---|---|---|
| `use` | required | `"desktop"`, or the class of a [custom notifier](#custom-notifiers) as `"module:Name"` |
| `on` | all | The kinds of events to be notified of |

All other keys are passed to the class.

## Events

| Kind | Sent when |
|---|---|
| `failed` | A decision or refit failed, was rejected, missed or interrupted, or a new model could not be loaded |
| `halted` | A deployment halted itself because of `max_drawdown` |
| `orders` | The broker rejected orders, or trades were not completely filled |
| `trouble` | The broker or the data could not be reached for 5 minutes, and when they can be again |
| `daemon` | The daemon started or stopped |

Notifications contain the name of the deployment, its mode and the reason. They never contain equity, prices or
weights. The reason can name symbols.

> [!NOTE]
> A daemon that crashes, or a computer that is switched off, cannot send anything. To notice this, use an external
> monitoring service.

## Desktop notifications

`use = "desktop"` shows notifications on the computer that runs the daemon. It uses `osascript` on macOS and
`notify-send` on Linux, which is part of `libnotify`. The daemon has to run in the session of a logged-in user. For a
server, write a custom notifier.

On macOS, notifications appear under *Script Editor* in the system settings, where they may have to be allowed.

## Custom notifiers

A notifier is a class with a method `send`:

```python
# my_notifiers.py, in the workspace
import os
import smtplib
from email.message import EmailMessage


class Email:
    def __init__(self, host, sender, to):
        self.host, self.sender, self.to = host, sender, to

    def send(self, notice):
        message = EmailMessage()
        message["From"], message["To"] = self.sender, self.to
        message["Subject"] = notice.title
        message.set_content(notice.text or notice.title)
        with smtplib.SMTP_SSL(self.host, timeout=30) as server:
            server.login(self.sender, os.environ["MAIL_PASSWORD"])
            server.send_message(message)
```

```toml
[notify.email]
use = "my_notifiers:Email"
host = "smtp.example.com"
sender = "desk@example.com"
to = "me@example.com"
on = ["failed", "halted"]
```

A `Notice` has these attributes:

| Attribute | Description |
|---|---|
| `kind` | One of the [kinds of events](#events), or `"test"` |
| `title` | One line, such as `day-1 (live): decide failed` |
| `text` | Details. Can be empty |
| `deployment`, `mode` | The deployment and `"paper"` or `"live"`. `None` for events of the daemon |
| `at` | Time of the event, in UTC |

- Read passwords from environment variables rather than from `config.toml`.
- Set a timeout for network connections.
- Raise an error if the delivery fails. The daemon writes it to its log. It does not try again.

Every notifier runs in its own thread with a queue of 100 notices. If a notifier is slow or fails, neither trading nor
other notifiers are affected. When the daemon stops, it waits up to 10 seconds for remaining notices.
