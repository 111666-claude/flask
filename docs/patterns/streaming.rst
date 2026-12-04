Streaming Contents
==================

Sometimes you want to send an enormous amount of data to the client, much
more than you want to keep in memory.  When you are generating the data on
the fly though, how do you send that back to the client without the
roundtrip to the filesystem?

The answer is by using generators and direct responses.

HTTP Response Behavior
----------------------

**Headers cannot be changed after the streaming response starts.**

When using streaming, it's important to be aware of the order than an HTTP
response is sent. All headers must be sent first, then the body. More headers
cannot be sent after the body has begun. Therefore, you must make sure all
headers are set before starting the response, outside the generator.

In particular, if the generator will access ``session``, be sure to do so in the
view as well so that the ``Vary: cookie`` header will be set. Do not modify the
session in the generator, as the ``Set-Cookie`` header will already be sent.


Basic Usage
-----------

This is a basic view function that generates a lot of CSV data on the fly.
The trick is to have an inner function that uses a generator to generate
data and to then invoke that function and pass it to a response object::

    @app.route('/large.csv')
    def generate_large_csv():
        def generate():
            for row in iter_all_rows():
                yield f"{','.join(row)}\n"
        return generate(), {"Content-Type": "text/csv"}

Each ``yield`` expression is directly sent to the browser.  Note though
that some WSGI middlewares might break streaming, so be careful there in
debug environments with profilers and other things you might have enabled.

Streaming from Templates
------------------------

The Jinja template engine supports rendering a template piece by
piece, returning an iterator of strings. Flask provides the
:func:`~flask.stream_template` and :func:`~flask.stream_template_string`
functions to make this easier to use.

.. code-block:: python

    from flask import stream_template

    @app.get("/timeline")
    def timeline():
        return stream_template("timeline.html")

The parts yielded by the render stream tend to match statement blocks in
the template.


Streaming with Context
----------------------

When a view returns a streaming body (a generator, iterator, or open file),
Flask separates the request context lifecycle from response iteration. The
request and app contexts stay associated with the response while the WSGI
server iterates the body: the context is activated around each chunk and
around ``close``, so the :data:`.request`, :data:`.session`, :data:`.g` and
:data:`.current_app` proxies work inside the generator and its ``finally``
blocks. The :meth:`~flask.Flask.teardown_request` and
:meth:`~flask.Flask.teardown_appcontext` callbacks run exactly once, after the
iterator reaches its terminal state:

* the generator is exhausted normally (success);
* the generator raises (failure), with the original error passed to teardown
  and preserved as the error observed by the server;
* the server closes the iterator early because the client disconnected
  (cancellation), in which case teardown receives :exc:`GeneratorExit`.

Closing the iterator also propagates ``close`` to the wrapped generator or
file, so ``finally`` blocks and temporary resources are released. If a
teardown callback raises while the stream already failed or was cancelled, the
primary stream error is preserved and the teardown errors are collected rather
than replacing it.

The :func:`.stream_with_context` wrapper is still available for the common case
of keeping the context around a generator, and remains useful when a
generator is iterated outside the WSGI response path. It forwards chunks and
ensures the wrapped iterator's ``close`` is called exactly once.

.. code-block:: python

    from flask import stream_with_context, request
    from markupsafe import escape

    @app.route('/stream')
    def streamed_response():
        def generate():
            yield '<p>Hello '
            yield escape(request.args['name'])
            yield '!</p>'
        return stream_with_context(generate())

It can also be used as a decorator.

.. code-block:: python

    @stream_with_context
    def generate():
        ...

    return generate()

The :func:`~flask.stream_template` and
:func:`~flask.stream_template_string` functions automatically
use :func:`~flask.stream_with_context` if a request is active.

.. note::

    The header and session caveats above still apply: all headers, including
    ``Set-Cookie`` and ``Vary``, must be set before the first chunk is sent.
    Do not modify the session from the generator.

Testing Disconnects and Cleanup
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The test client returns a response whose iterator can be closed early to
simulate a client disconnect:

.. code-block:: python

    rv = client.get("/stream", buffered=False)
    next(iter(rv.response))  # read the first chunk
    rv.close()              # server-side close on disconnect

After ``rv.close()``, the generator's ``finally`` blocks and the request
teardown callbacks have run. Use counters or resource objects with a ``closed``
flag in the test to assert that cleanup happened exactly once. Calling
``close`` again is idempotent and does not run teardown a second time.
