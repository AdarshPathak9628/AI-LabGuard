import network
import time
import random
from machine import Pin, PWM
from umqtt.simple import MQTTClient

print('Starting AI LabGuard...')

TOPIC = b'labguard_yourname_1234'  # must match TOPIC in app.py

red = Pin(25, Pin.OUT)
green = Pin(26, Pin.OUT)
buzzer = PWM(Pin(27))
buzzer.freq(1000)
buzzer.duty_u16(0)

green.value(1)
red.value(0)


def connect_wifi():
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    wlan.connect('Wokwi-GUEST', '')
    while not wlan.isconnected():
        time.sleep(0.2)
    print('WiFi connected')


def on_message(topic, msg):
    print('Message:', topic, msg)
    if topic.endswith(b'/status'):
        s = int(msg)
        green.value(1 if s == 0 else 0)
        red.value(1 if s > 0 else 0)
    elif topic.endswith(b'/buzzer'):
        buzzer.duty_u16(32768 if msg == b'1' else 0)


def connect_mqtt():
    client_id = b'wokwi-labguard-' + str(random.getrandbits(16)).encode()
    client = MQTTClient(client_id, 'broker.hivemq.com', 1883, keepalive=60)
    client.set_callback(on_message)
    client.connect()
    client.subscribe(TOPIC + b'/status')
    client.subscribe(TOPIC + b'/buzzer')
    print('MQTT connected')
    return client


connect_wifi()
client = None
last_ping = time.time()

while True:
    try:
        if client is None:
            client = connect_mqtt()
        client.check_msg()
        if time.time() - last_ping > 30:
            client.ping()
            last_ping = time.time()
    except Exception as e:
        print('MQTT error:', e)
        client = None
        time.sleep(2)
    time.sleep(0.1)